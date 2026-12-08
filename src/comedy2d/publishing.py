"""Ordered, explicitly authorized private uploads for verified series episodes."""
import json
import shutil
import tempfile
from pathlib import Path
from .studio import inspect_production, parse_package
from .approval import review, validate_metadata
from .engine.batch import digest
from src.youtube.uploader import (YouTubeUploader, _upload_lock, _atomic_write_json,
    _validate_mp4_file, _validate_metadata, _utc_now_iso)


def queue(package, output):
    series, rows, locked = inspect_production(package, output)
    for row in rows:
        path = row['path'].with_suffix('.upload.json')
        record = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        row['upload'] = record
        row['review'] = review(package, output, row['number'])['decision']
    return series, rows, locked


def next_episode(rows):
    for row in rows:
        record = row['upload']
        if record.get('status') == 'completed' and record.get('video_id'):
            if row['status'] != 'completed' or digest(row['path']) != record.get('file_sha256'):
                return None
            continue
        if record or row['status'] != 'completed' or row['review'] != 'approved':
            return None
        return row
    return None


def upload_next(package, output, *, number, confirmed, made_for_kids, synthetic, uploader=None, expected=None):
    if confirmed is not True or type(made_for_kids) is not bool or type(synthetic) is not bool:
        raise ValueError('Explicit upload confirmation and audience disclosures required')
    output = Path(output)
    with _upload_lock(output / '.series_upload.lock'):
        series, rows, locked = queue(package, output)
        row = next_episode(rows)
        if locked or row is None or row['number'] != number:
            raise ValueError('Next episode is not eligible for upload')
        path = row['path']
        sha = digest(path)
        approval = json.loads((path.parent / f'review_{number:03d}.json').read_text(encoding='utf-8'))
        if approval.get('decision') != 'approved' or approval.get('video_sha256') != sha or approval.get('package_sha256') != parse_package(Path(package).read_bytes())[1]:
            raise ValueError('Approval changed; review again')
        metadata = approval['metadata']
        if expected is not None and (expected['sha'] != sha or expected['metadata'] != metadata):
            raise ValueError('Scheduled authorization changed')
        validate_metadata(metadata)
        title, description, tags = _validate_metadata(**metadata, upload_confirmed=True, self_declared_made_for_kids=made_for_kids, privacy_status='private')
        for prior in output.glob('*/episode_*.upload.json'):
            record = json.loads(prior.read_text(encoding='utf-8'))
            if record.get('file_sha256') == sha:
                raise ValueError('Identical video has an existing upload attempt; reconcile before retrying')
        uploader = uploader or YouTubeUploader()
        channel = uploader.client.verify_channel()
        record_path = path.with_suffix('.upload.json')
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            snapshot = Path(tmp) / 'video.mp4'
            shutil.copyfile(path, snapshot)
            _validate_mp4_file(snapshot)
            if digest(snapshot) != sha:
                raise ValueError('Video changed during preparation')
            intent = {'status':'in_progress','file_sha256':sha,'channel_id':channel.channel_id,'title':title,'privacy_status':'private','started_at':_utc_now_iso(),'metadata':metadata,'self_declared_made_for_kids':made_for_kids,'contains_synthetic_media':synthetic}
            _atomic_write_json(record_path, intent)
            try:
                response = uploader._execute_resumable_upload(video_path=snapshot,title=title,description=description,tags=tags,category_id='23',self_declared_made_for_kids=made_for_kids,contains_synthetic_media=synthetic,progress_callback=None,record_path=record_path,intent_record=intent)
                video_id = response.get('id')
                if not isinstance(video_id,str) or not video_id.strip():
                    raise ValueError('Missing remote video ID')
                intent.update(status='completed',video_id=video_id,video_url=f'https://www.youtube.com/watch?v={video_id}',uploaded_at=_utc_now_iso())
                _atomic_write_json(record_path,intent)
            except Exception:
                intent['status']='uncertain'
                _atomic_write_json(record_path,intent)
                raise
        return intent
