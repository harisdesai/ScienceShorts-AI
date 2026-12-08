"""Render validated episode JSON to an atomic MP4, streaming one frame at a time."""
import json
import subprocess
import tempfile
import time
from pathlib import Path
from threading import Timer
from .schema import validate_episode
from .audio_timeline import synthesize_timeline
from .sfx import mix_audio
from .compositor import FrameCompositor


def encode_frames(compositor, audio_path, output_path, client, encoder, timeout=300):
    import pygame
    cmd = [client.ffmpeg_bin, '-y', '-loglevel', 'error', '-f', 'rawvideo',
           '-pix_fmt', 'rgb24', '-s', '1080x1920', '-r', str(compositor.timeline.fps),
           '-i', '-', '-i', str(audio_path), '-map', '0:v:0', '-map', '1:a:0',
           '-c:v', encoder, '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
           '-movflags', '+faststart', str(output_path)]
    if encoder == 'libx264':
        cmd[cmd.index('-pix_fmt', cmd.index('-c:v')):cmd.index('-pix_fmt', cmd.index('-c:v'))] = ['-preset', 'veryfast']
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors) as proc:
            timer = Timer(timeout, proc.kill)
            timer.daemon = True
            timer.start()
            try:
                for frame in compositor.frames():
                    proc.stdin.write(pygame.image.tostring(frame, 'RGB'))
                proc.stdin.close()
                code = proc.wait()
            except BrokenPipeError:
                code = proc.wait()
                if code == 0:
                    raise RuntimeError('Encoder closed input prematurely')
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if code:
                errors.seek(0)
                raise RuntimeError(f'FFmpeg {encoder} failed ({code}): {errors.read()[-1000:].decode(errors="replace")}')


def validate_video(info, duration, fps=30):
    if (info['width'], info['height'], info['fps'], info['video_codec'], info['audio_codec'], info['pix_fmt']) != (1080,1920,fps,'h264','aac','yuv420p'):
        raise ValueError(f'Unexpected video format: {info}')
    if not abs(info['duration']-duration) <= .1:
        raise ValueError(f'Unexpected video duration: {info}')


def render_episode(payload, output_path, cache_dir, *, client=None, tts_factory=None):
    from src.video.ffmpeg_client import FFmpegClient
    episode = validate_episode(payload)
    output_path = Path(output_path)
    if output_path.suffix.lower() != '.mp4':
        raise ValueError('Output must be MP4')
    client = client or FFmpegClient()
    client.check_availability()
    encoder = client.select_video_encoder()
    start = time.perf_counter()
    timeline = synthesize_timeline(episode, Path(cache_dir), tts_factory=tts_factory)
    audio_seconds = time.perf_counter()-start
    compositor = FrameCompositor(episode, timeline)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as temp:
        audio = mix_audio(episode, timeline, Path(temp)/'audio.wav')
        video = Path(temp)/'video.mp4'
        try:
            encode_frames(compositor, audio, video, client, encoder)
        except RuntimeError:
            if encoder != 'h264_nvenc':
                raise
            encoder = 'libx264'
            encode_frames(compositor, audio, video, client, encoder)
        info = client.probe_video(video)
        validate_video(info, timeline.total_duration_sec, timeline.fps)
        video.replace(output_path)
    return dict(info, output=str(output_path), encoder=encoder, frames=compositor.frame_count,
                audio_seconds=audio_seconds, total_seconds=time.perf_counter()-start,
                max_gap_ms=timeline.max_gap_sec*1000)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cache', type=Path, default=Path('outputs/cache/comedy2d/engine_tts'))
    args = parser.parse_args()
    print(json.dumps(render_episode(json.loads(args.episode.read_text(encoding='utf-8-sig')), args.output, args.cache), indent=2))


if __name__ == '__main__':
    main()
