"""Streamlit series production page; no publishing actions."""
from pathlib import Path
import streamlit as st
from .studio import import_package, inspect_production
from .worker import launch, status, cancel
import time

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
        st.video(str(selected['path']))
    st.caption('Publishing is not enabled on this page. Completed renders are not upload approvals.')
