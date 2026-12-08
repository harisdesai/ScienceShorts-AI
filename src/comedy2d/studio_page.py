"""Streamlit series production page; no publishing actions."""
from pathlib import Path
import streamlit as st
from .studio import import_package, inspect_production
from .worker import launch, status, cancel
import time
from .approval import review

REGISTRY = Path('outputs/series_packages')
OUTPUT = Path('outputs/series')
CACHE = Path('outputs/cache/comedy2d/engine_tts')
WORKER = Path('outputs/series_worker')


@st.fragment(run_every=2)
def render_series_studio():
    st.header('Series Studio')
    st.caption('Import, render, resume and preview a complete animated season locally.')
    upload = st.file_uploader('Series JSON package', type=['json'], key='series_upload')
    if st.button('Validate and import', disabled=upload is None):
        try:
            path = import_package(upload.getvalue(), REGISTRY)
            st.success(f'Imported {path.name}')
        except Exception as exc:
            st.error(str(exc))
    packages = sorted(REGISTRY.glob('*.json'))
    if not packages:
        st.info('Import a series package to begin.')
        return
    package = st.selectbox('Select series', packages, format_func=lambda p: p.stem)
    try:
        series, rows, locked = inspect_production(package, OUTPUT)
    except Exception as exc:
        st.error(f'Cannot inspect production: {exc}')
        return
    st.subheader(series.title)
    complete = sum(r['status'] == 'completed' for r in rows)
    a, b, c = st.columns(3)
    a.metric('Episodes', len(rows)); b.metric('Verified videos', complete); c.metric('Remaining', len(rows)-complete)
    st.progress(complete / len(rows))
    st.dataframe([{k: r[k] for k in ('number','title','status','error')} for r in rows], hide_index=True)
    if locked:
        st.warning('Series is locked by a producer. If interrupted, confirm the producer has exited before manually removing its .production.lock file.')
    if st.button('Refresh status'):
        st.rerun()
    worker, busy = status(WORKER)
    if worker:
        elapsed = max(0, int(worker.get('finished', time.time()) - worker.get('started', time.time())))
        st.caption(f"Worker: {worker.get('status')} | {elapsed}s | {Path(worker.get('package', '')).stem}")
        if worker.get('error'):
            st.error(worker['error'])
    if busy:
        st.info('Background production active. Stop waits for the current episode.')
        if st.button('Stop after current episode', disabled=(WORKER / 'cancel').exists()):
            cancel(WORKER)
            st.rerun(scope='fragment')
        if (WORKER / 'cancel').exists():
            st.caption('Stop requested.')
    if st.button('Render / resume series', disabled=busy or locked or complete == len(rows), type='primary'):
        try:
            launch(package, WORKER, OUTPUT, CACHE)
            st.rerun(scope='fragment')
        except Exception as exc:
            st.error(f'Cannot start production: {exc}')
    log = WORKER / 'worker.log'
    if log.exists():
        with st.expander('Worker log (last 8 KiB)'):
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size - 8192))
                st.code(stream.read().decode('utf-8', errors='replace'))
    ready = [r for r in rows if r['status'] == 'completed']
    if ready:
        selected = st.selectbox('Preview verified episode', ready, format_func=lambda r: f"{r['number']:03d} — {r['title']}")
        left, right = st.columns([1, 2])
        with left:
            st.video(str(selected['path']), width=300)
        with right:
            number = selected['number']
            key = f"{series.series_id}_{number}"
            record = review(package, OUTPUT, number)
            st.write(f"Review status: {record['decision']}")
            with st.form(f'review_{key}'):
                title = st.text_input('YouTube title', record['metadata']['title'], key=f'title_{key}')
                description = st.text_area('Description', record['metadata']['description'], key=f'desc_{key}')
                tags = st.text_input('Tags (comma separated)', ', '.join(record['metadata']['tags']), key=f'tags_{key}')
                checked = st.checkbox('I reviewed this video and its metadata', key=f'checked_{key}')
                a,b,c = st.columns(3)
                approve = a.form_submit_button('Approve', disabled=locked or busy)
                reject = b.form_submit_button('Reject', disabled=locked or busy)
                draft = c.form_submit_button('Save draft', disabled=locked or busy)
                if approve or reject or draft:
                    try:
                        if approve and not checked:
                            raise ValueError('Confirm review first')
                        review(package, OUTPUT, number, {'title':title,'description':description,'tags':[t.strip() for t in tags.split(',') if t.strip()]}, 'approved' if approve else 'rejected' if reject else 'pending')
                        st.success('Review saved')
                    except Exception as exc:
                        st.error(str(exc))
    st.divider()
    st.subheader('Private publishing queue')
    from .publishing import queue, next_episode, upload_next, reconcile
    try:
        _, publish_rows, publish_locked = queue(package, OUTPUT)
        st.dataframe([{'episode': r['number'], 'review': r['review'], 'upload': r['upload'].get('status','pending'), 'video ID': r['upload'].get('video_id','')} for r in publish_rows], hide_index=True)
        for r in publish_rows:
            if r['upload'].get('status') in ('uncertain', 'in_progress'):
                with st.form(f"reconcile_{series.series_id}_{r['number']}"):
                    st.warning(f"Episode {r['number']}: verify the actual video in YouTube Studio first.")
                    remote = st.text_input('Existing YouTube video ID')
                    verified = st.checkbox('I verified this is the exact uploaded episode')
                    if st.form_submit_button('Reconcile existing upload'):
                        reconcile(package, OUTPUT, number=r['number'], video_id=remote, confirmed=verified)
                        st.rerun(scope='fragment')
        candidate = next_episode(publish_rows)
        if candidate is None:
            st.info('No eligible next episode. Review pending episodes or reconcile any prior upload attempt before continuing.')
        else:
            n = candidate['number']
            with st.form(f'publish_{series.series_id}_{n}'):
                st.write(f"Next private upload: {n:03d} — {candidate['title']}")
                kids = st.radio('Made for kids?', ['Choose', 'Yes', 'No'])
                synthetic = st.radio('Requires altered or synthetic content disclosure?', ['Choose', 'Yes', 'No'])
                confirm = st.checkbox('I authorize this episode to be uploaded privately to the configured YouTube channel')
                if st.form_submit_button('Upload next episode privately', disabled=busy or publish_locked):
                    if not confirm or 'Choose' in (kids, synthetic):
                        st.error('Confirm upload and select both disclosures.')
                    else:
                        with st.spinner('Uploading privately...'):
                            result = upload_next(package, OUTPUT, number=n, confirmed=True, made_for_kids=kids=='Yes', synthetic=synthetic=='Yes')
                        st.success(f"Uploaded: {result['video_url']}")
    except Exception:
        st.error('Publishing could not continue. Check local upload records and YouTube Studio before retrying.')
    st.divider()
    st.subheader('Private upload schedule')
    st.caption('Detached worker runs while the laptop is awake. No public release is scheduled.')
    from .scheduler import authorize, load, pause
    from .publish_worker import launch as launch_publisher
    try:
        plan = load(package, OUTPUT)
        if plan:
            st.write('Schedule: ' + plan['status'])
            if plan['status'] == 'active':
                if st.button('Pause scheduled uploads'):
                    pause(package, OUTPUT)
                    st.rerun(scope='fragment')
                st.caption(f"Next due in {max(0, int(plan['due']-time.time()))} seconds")
                if st.button("Start / recover publishing worker"):
                    launch_publisher(package, OUTPUT)
                    st.success("Worker launch requested; inspect schedule status and worker log.")
            elif plan.get('error'):
                st.warning(plan['error'])
        if not plan or plan['status'] != 'active':
            with st.form(f'schedule_{series.series_id}'):
                minutes = st.number_input('Minutes between private uploads', min_value=1, max_value=10080, value=1440, step=1)
                kids = st.radio('All remaining episodes made for kids?', ['Choose','Yes','No'])
                synthetic = st.radio('All remaining episodes require synthetic content disclosure?', ['Choose','Yes','No'])
                confirmed = st.checkbox('I authorize all remaining approved episodes for private upload with these disclosures and this interval; first upload is due immediately.')
                if st.form_submit_button('Authorize schedule / resume', disabled=busy or locked):
                    if 'Choose' in (kids,synthetic):
                        raise ValueError('Select both disclosures')
                    authorize(package,OUTPUT,confirmed=confirmed,kids=kids=='Yes',synthetic=synthetic=='Yes',interval=int(minutes)*60)
                    launch_publisher(package, OUTPUT)
                    st.rerun(scope='fragment')
    except Exception:
        st.error('Schedule could not continue. Check approvals, locks and upload records.')
