"""Session-owned LIBERO video: read-only renders, bounded encoder writes."""
from pathlib import Path
import json
import logging
import os
import select
import shutil
import subprocess
import time

logger = logging.getLogger(__name__)


class SessionVideo:
    def __init__(self, directory, session_id, every_n_steps=1):
        self.directory = Path(directory)
        if not self.directory.is_absolute():
            raise ValueError('Video directory must be absolute')
        if type(every_n_steps) is not int or every_n_steps < 1:
            raise ValueError('every_n_steps must be positive')
        self.directory.mkdir(parents=True, exist_ok=True)
        if any((self.directory / n).exists() for n in ('rollout.mp4', 'rollout.part.mp4', 'video.json')):
            raise ValueError('Refusing to overwrite an existing session recording')
        self.session_id, self.stride = session_id, every_n_steps
        self.process = self.stderr = self.index = None
        self.frames, self.last_step, self.error = 0, None, None
        self.closed = self.saved = False
        self.fps = self.first_time = self.last_time = None
        self.render_seconds = self.write_seconds = 0.0
        self._metadata('pending_reset')

    def _metadata(self, status):
        data = dict(schema='libero-control-video-v1', session_id=self.session_id,
                    status=status, error=self.error, frames=self.frames, fps=self.fps,
                    every_n_control_steps=self.stride, cameras=['main', 'wrist'],
                    layout='main left, wrist right; raw RGB, caption below',
                    time_basis='simulation time; model thinking and tool latency are omitted',
                    playback='constant frame rate; terminal partial interval may differ by less than one sample period',
                    first_sim_time=self.first_time, last_sim_time=self.last_time,
                    last_control_step=self.last_step, render_seconds=self.render_seconds,
                    encoder_write_seconds=self.write_seconds, finalized=self.closed,
                    path='rollout.mp4' if self.saved else 'rollout.part.mp4' if self.frames else None)
        target=self.directory/'video.json'; temp=self.directory/'video.json.tmp'
        temp.write_text(json.dumps(data, indent=2)+'\n'); temp.replace(target)

    def _fail(self, exc, *, stop_encoder=False):
        if self.error is None:
            self.error=f'{type(exc).__name__}: {exc}'[:1000]
            logger.warning('Session video disabled for %s: %s', self.session_id, self.error)
        if stop_encoder and self.process is not None and self.process.poll() is None:
            self.process.kill()
            try:self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:pass
        try:self._metadata('failed')
        except Exception:logger.exception('Could not save video failure metadata')

    def _start(self, width, height, frequency):
        encoder=shutil.which('ffmpeg')
        if encoder is None:
            import imageio_ffmpeg
            encoder=imageio_ffmpeg.get_ffmpeg_exe()
        self.fps=float(frequency)/self.stride
        if not 0 < self.fps <= 1000:raise ValueError('Invalid simulation frequency')
        self.stderr=(self.directory/'video-encoder.log').open('wb')
        self.process=subprocess.Popen([encoder, '-hide_banner', '-loglevel', 'error', '-nostdin',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
            '-r', str(self.fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-preset', 'veryfast', '-crf', '23', '-threads', '1', '-pix_fmt', 'yuv420p',
            '-movflags', '+frag_keyframe+empty_moov+default_base_moof',
            str(self.directory/'rollout.part.mp4')], stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=self.stderr)
        os.set_blocking(self.process.stdin.fileno(), False)
        self.index=(self.directory/'video-frames.jsonl').open('w', buffering=1)

    def _write(self, frame):
        pending=memoryview(frame.tobytes()); deadline=time.monotonic()+2.0
        fd=self.process.stdin.fileno()
        while pending:
            if self.process.poll() is not None:raise RuntimeError('Video encoder exited')
            remaining=deadline-time.monotonic()
            if remaining <= 0:raise TimeoutError('Video encoder write exceeded 2 seconds')
            if not select.select([], [fd], [], remaining)[1]:continue
            try:n=os.write(fd, pending)
            except BlockingIOError:continue
            pending=pending[n:]

    def capture(self, environment, *, force=False):
        if self.closed or self.error is not None:return
        step=environment.step_count
        if step == self.last_step or (not force and step % self.stride):return
        writing=False
        try:
            import numpy as np
            from PIL import Image, ImageDraw
            start=time.monotonic(); images,timestamp=environment.get_video_images()
            a,b=images['main'],images['wrist']
            if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8 or b.dtype != np.uint8:
                raise ValueError('Video requires equally sized uint8 main/wrist RGB')
            h,w=a.shape[:2]; width=2*w; height=h+24
            width += width % 2; height += height % 2
            canvas=Image.new('RGB',(width,height));canvas.paste(Image.fromarray(a),(0,0));canvas.paste(Image.fromarray(b),(w,0))
            ImageDraw.Draw(canvas).text((4,h+4),f'MAIN | WRIST   sim={timestamp:.3f}s step={step}',fill='white')
            self.render_seconds+=time.monotonic()-start
            if self.process is None:self._start(width,height,environment.fps)
            start=time.monotonic();writing=True;self._write(np.asarray(canvas));writing=False;self.write_seconds+=time.monotonic()-start
            self.index.write(json.dumps(dict(frame=self.frames,control_step=step,sim_time=timestamp))+'\n')
            self.frames+=1;self.last_step=step;self.last_time=timestamp
            if self.first_time is None:self.first_time=timestamp
            if self.frames == 1 or self.frames % 250 == 0:self._metadata('recording')
        except Exception as exc:self._fail(exc,stop_encoder=writing)

    def close(self, environment=None):
        if self.closed:return
        try:
            if environment is not None:self.capture(environment,force=True)
            if self.process is not None:
                self.process.stdin.close()
                if self.process.wait(timeout=10) != 0:
                    raise RuntimeError('Video encoder failed; see video-encoder.log')
            if self.frames:
                (self.directory/'rollout.part.mp4').replace(self.directory/'rollout.mp4')
                self.saved=True
        except Exception as exc:self._fail(exc,stop_encoder=True)
        finally:
            for stream in (self.index,self.stderr):
                if stream is not None:
                    try:stream.close()
                    except Exception:pass
            self.closed=True
            try:self._metadata('partial' if self.error and self.saved else 'failed' if self.error else 'complete' if self.frames else 'no_frames')
            except Exception:logger.exception('Could not finalize video metadata')


async def configure_recording(worker, directory, recording, session_id, environment, every_n_steps):
    """Optional driver attachment; recording failure never rejects an episode."""
    if environment != "libero":
        return False
    folder = Path(directory).resolve() / recording["relative_path"]
    try:
        await worker.configure_video(dict(
            directory=str(folder), session_id=session_id,
            every_n_steps=every_n_steps))
        return True
    except Exception as exc:
        logger.exception("Video setup failed; continuing episode %s", session_id)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "video.json").write_text(json.dumps(dict(
                status="failed", finalized=True, session_id=session_id,
                error=f"{type(exc).__name__}: {exc}")))
        except Exception:
            logger.exception("Could not save video failure metadata")
        return False


class VideoEnvironment:
    """Episode-local decorator. Delegate control/observations, observe reset/step/close."""

    def __init__(self, environment, *, resolution=256, initialized=False, **configuration):
        if isinstance(environment, VideoEnvironment):
            raise ValueError("Video is already configured for this episode")
        size = (resolution, resolution) if isinstance(resolution, int) else tuple(resolution)
        if len(size) != 2 or any(type(n) is not int or n < 1 for n in size):
            raise ValueError("Video resolution must be positive [height, width]")
        object.__setattr__(self, "_environment", environment)
        object.__setattr__(self, "_resolution", size)
        object.__setattr__(self, "_initialized", initialized)
        object.__setattr__(self, "_recording", SessionVideo(**configuration))
        if initialized:
            # Worker startup already reset the episode; attach without another reset.
            self._capture(force=True)

    def __getattr__(self, name):
        return getattr(self._environment, name)

    def __setattr__(self, name, value):
        setattr(self._environment, name, value)

    def _capture(self, *, force=False):
        try:
            self._recording.capture(self, force=force)
        except Exception:
            logger.exception("Video capture failed; continuing episode")

    def reset(self, **kwargs):
        object.__setattr__(self, "_initialized", False)
        result = self._environment.reset(**kwargs)
        object.__setattr__(self, "_initialized", result.get("error") is None)
        if self._initialized:
            self._capture(force=True)
        return result

    def step(self, action):
        try:
            return self._environment.step(action)
        finally:
            self._capture()

    def close(self):
        try:
            self._recording.close(self if self._initialized else None)
        except Exception:
            logger.exception("Video cleanup failed; closing environment")
        finally:
            self._environment.close()

    def get_video_images(self):
        """Render RGB without calling the model observation/depth pipeline."""
        sim = self._environment.env.env.sim
        height, width = self._resolution
        images = {name: sim.render(height=height, width=width, camera_name=camera)[::-1].copy()
                  for name, camera in (("main", "agentview"), ("wrist", "robot0_eye_in_hand"))}
        return images, float(sim.data.time)
