"""AI 전화 비서: 맥의 'iPhone에서 통화' 소리를 BlackHole로 받아 Claude가 대화한다.

소리 흐름
  상대방 목소리: FaceTime 출력 → (다중 출력 장치) → BlackHole 2ch → 이 프로그램(STT)
  AI 목소리:     이 프로그램(TTS, macOS say) → BlackHole 16ch → FaceTime 마이크 → 상대방
"""

import argparse
import datetime as dt
import json
import os
import pathlib
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import wave

import anthropic
import numpy as np
import requests
import sounddevice as sd
from websockets.sync.client import connect as ws_connect

# ── 설정 ────────────────────────────────────────────────────────────
LISTEN_DEVICE = "BlackHole 2ch"    # 상대방 목소리가 들어오는 장치
SPEAK_DEVICE = "BlackHole 16ch"    # AI 목소리를 내보내는 장치
MONITOR_DEVICE = "MacBook Pro 스피커"  # AI 목소리를 내가 듣는 장치(다중 출력 장치로 두면 AI가 자기 목소리를 듣는다)
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"  # 전화 음성에서 small은 많이 틀린다(0.7초 vs 0.2초)
VOICE = "Yuna"                     # say -v '?' | grep ko_KR 로 다른 목소리 확인
SPEECH_RATE = 210                  # 말하기 속도(분당 단어)
# .env에 키가 있으면 아래 서비스를 쓰고, 없으면 Whisper(받아 적기)와 macOS say(목소리)로 돌아간다
SONIOX_MODEL = "stt-rt-v6"         # 실시간 받아 적기(SONIOX_API_KEY)
ELEVEN_MODEL = "eleven_flash_v2_5" # 목소리(ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID)
ELEVEN_SR = 24000
ELEVEN_VOICE = "cjVigY5qzO86Huf0OWal"  # Eric(남자, 부드러움). 무료 플랜은 기본 목소리만 API로 쓸 수 있다

CAPTURE_SR = 48000
STT_SR = 16000
BLOCK_SEC = 0.03
SILENCE_END_SEC = 0.4              # 이만큼 조용하면 상대 말이 끝난 것으로 본다
MIN_SPEECH_SEC = 0.35
MAX_SPEECH_SEC = 20
BARGE_IN_SEC = 0.2                 # AI가 말하는 중 상대 소리가 이만큼 이어지면 끼어든 것으로 본다

END_MARK = "[END]"
# Whisper가 무음에서 자주 지어내는 문장
HALLUCINATIONS = ("시청해주셔서", "구독과 좋아요", "MBC 뉴스", "자막 제공", "감사합니다.")


def log(who, text):
    print(f"[{dt.datetime.now():%H:%M:%S}] {who}: {text}", flush=True)


def find_device(name, kind):
    for i, d in enumerate(sd.query_devices()):
        if name.lower() in d["name"].lower() and d[f"max_{kind}_channels"] > 0:
            return i
    sys.exit(f"'{name}' 장치를 찾을 수 없다. README의 설치 단계를 확인한다.")


# ── 말하기(TTS) ─────────────────────────────────────────────────────
class Speaker:
    """문장 단위로 받아 순서대로 읽는다. 말하는 동안에는 is_speaking이 켜진다.

    interrupt()를 부르면 읽던 문장을 끊고 남은 문장을 버린다. gen(차례 번호)이 바뀌므로
    이전 차례에서 늦게 도착한 문장도 읽지 않는다.
    """

    def __init__(self, monitor):
        self.monitor = monitor
        self.out_dev = find_device(SPEAK_DEVICE, "output")
        self.mon_dev = find_device(MONITOR_DEVICE, "output") if monitor else None
        self.q = queue.Queue()
        self.busy = threading.Event()
        self.lock = threading.Lock()
        self.procs = []
        self.gen = 0
        self.spoken = []          # 이번 차례에 실제로 읽기 시작한 문장
        self.interrupted = False  # 이번 차례가 끼어들기로 끊겼는지
        threading.Thread(target=self._run, daemon=True).start()

    def begin_turn(self):
        with self.lock:
            self.spoken = []
            self.interrupted = False
            return self.gen

    def say(self, text, gen):
        text = text.strip()
        with self.lock:
            if not text or gen != self.gen:
                return
            self.busy.set()
            self.q.put((gen, text))

    def interrupt(self):
        with self.lock:
            self.gen += 1
            self.interrupted = True
            while True:
                try:
                    self.q.get_nowait()
                    self.q.task_done()
                except queue.Empty:
                    break
            for p in self.procs:
                p.terminate()
            self.busy.clear()

    def wait(self):
        self.q.join()

    @property
    def is_speaking(self):
        return self.busy.is_set()

    def _chunks(self, text):
        """AI 목소리를 48kHz 모노 float32 조각으로 내준다."""
        key, voice = os.environ.get("ELEVENLABS_API_KEY"), os.environ.get("ELEVENLABS_VOICE_ID", ELEVEN_VOICE)
        if key and voice:
            # 스트리밍으로 받으면서 바로 튼다. 24kHz로 받아 48kHz로 늘린다
            r = requests.post(f"https://api.elevenlabs.io/v1/text-to-speech/{voice}/stream",
                              params={"output_format": f"pcm_{ELEVEN_SR}"},
                              headers={"xi-api-key": key},
                              json={"text": text, "model_id": ELEVEN_MODEL, "language_code": "ko",
                                    "apply_text_normalization": "on"},
                              stream=True, timeout=15)
            r.raise_for_status()
            rest = b""
            for data in r.iter_content(chunk_size=4800):
                data = rest + data
                cut = len(data) - len(data) % 2
                rest = data[cut:]
                pcm = np.frombuffer(data[:cut], dtype=np.int16).astype(np.float32) / 32768
                yield np.repeat(pcm, CAPTURE_SR // ELEVEN_SR)
            return
        # say -a 로 BlackHole 16ch에 바로 내보내면 3번 채널로만 나가 통화 마이크(1·2번)에 안 들린다.
        # 그래서 파일로 만든 뒤 1·2번 채널에 직접 튼다.
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            subprocess.run(["say", "-v", VOICE, "-r", str(SPEECH_RATE),
                            "--data-format=LEI16@48000", "-o", f.name, text])
            with wave.open(f.name) as w:
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        yield pcm.astype(np.float32) / 32768

    def _play(self, text, gen):
        step = int(CAPTURE_SR * 0.05)
        out = sd.OutputStream(device=self.out_dev, channels=2, samplerate=CAPTURE_SR, dtype="float32")
        mon = (sd.OutputStream(device=self.mon_dev, channels=1, samplerate=CAPTURE_SR, dtype="float32")
               if self.monitor else None)
        out.start()
        if mon:
            mon.start()
        try:
            for audio in self._chunks(text):
                for i in range(0, len(audio), step):
                    if gen != self.gen:  # 끼어들기로 끊겼다
                        return
                    part = audio[i:i + step]
                    out.write(np.repeat(part[:, None], 2, axis=1))
                    if mon:
                        mon.write(part[:, None])
        except requests.RequestException as e:
            log("시스템", f"목소리 생성 실패: {e}")
        finally:
            out.close()
            if mon:
                mon.close()

    def _run(self):
        while True:
            gen, text = self.q.get()
            with self.lock:
                if gen != self.gen:
                    self.q.task_done()
                    continue
                self.spoken.append(text)
            self._play(text, gen)
            self.q.task_done()
            if self.q.empty() and gen == self.gen:
                time.sleep(0.25)  # 통화 지연으로 남은 소리를 STT가 듣지 않게 잠깐 쉰다
                with self.lock:
                    if self.q.empty() and gen == self.gen:
                        self.busy.clear()


# ── 듣기(VAD + STT) ─────────────────────────────────────────────────
class Listener:
    """상대방 발화 한 덩어리가 끝날 때마다 텍스트를 utterances 큐에 넣는다."""

    def __init__(self, speaker, threshold, barge_in=True, monitor=True):
        import mlx_whisper

        self.whisper = mlx_whisper
        self.speaker = speaker
        self.threshold = threshold
        self.barge_in = barge_in
        self.utterances = queue.Queue()
        self._audio = queue.Queue()
        log("시스템", "음성 인식 모델 준비 중(처음엔 다운로드로 몇 분 걸린다)…")
        self.whisper.transcribe(np.zeros(STT_SR, dtype=np.float32),
                                path_or_hf_repo=WHISPER_MODEL, language="ko")
        dev = find_device(LISTEN_DEVICE, "input")
        self.stream = sd.InputStream(device=dev, channels=1, samplerate=CAPTURE_SR,
                                     blocksize=int(CAPTURE_SR * BLOCK_SEC),
                                     dtype="float32", callback=self._cb)
        self.stream.start()
        # 통화 소리는 BlackHole 2ch로만 오므로, 상대 목소리를 내 스피커로도 틀어 준다
        self._mon = queue.Queue() if monitor else None
        if monitor:
            threading.Thread(target=self._monitor, daemon=True).start()
        threading.Thread(target=self._run, daemon=True).start()

    def _cb(self, indata, frames, t, status):
        self._audio.put(indata[:, 0].copy())
        if self._mon is not None:
            self._mon.put(indata[:, 0].copy())

    def _monitor(self):
        dev = find_device(MONITOR_DEVICE, "output")
        with sd.OutputStream(device=dev, channels=1, samplerate=CAPTURE_SR, dtype="float32") as out:
            while True:
                out.write(self._mon.get())

    def _run(self):
        buf, speaking, silence = [], False, 0.0
        barge = []  # AI가 말하는 중 들어온 상대 소리
        while True:
            block = self._audio.get()
            loud = float(np.sqrt(np.mean(block ** 2))) > self.threshold
            if self.speaker.is_speaking:
                # 상대 소리가 BARGE_IN_SEC 넘게 이어지면 AI 말을 끊고, 그 소리부터 받아 적는다
                barge = barge + [block] if (loud and self.barge_in) else []
                if len(barge) * BLOCK_SEC < BARGE_IN_SEC:
                    buf, speaking, silence = [], False, 0.0
                    continue
                self.speaker.interrupt()
                log("시스템", "상대가 끼어들어 AI 말을 멈춘다")
                buf, speaking, silence, barge = barge[:-1], True, 0.0, []
            if loud:
                speaking, silence = True, 0.0
            elif speaking:
                silence += BLOCK_SEC
            if speaking:
                buf.append(block)
            dur = len(buf) * BLOCK_SEC
            if speaking and (silence >= SILENCE_END_SEC or dur >= MAX_SPEECH_SEC):
                if dur - silence >= MIN_SPEECH_SEC:
                    self._transcribe(np.concatenate(buf))
                buf, speaking, silence = [], False, 0.0

    def _transcribe(self, audio48k):
        n = len(audio48k) // 3 * 3
        audio = audio48k[:n].reshape(-1, 3).mean(axis=1).astype(np.float32)  # 48k → 16k
        text = self.whisper.transcribe(audio, path_or_hf_repo=WHISPER_MODEL, language="ko",
                                       condition_on_previous_text=False)["text"].strip()
        if text and not any(h in text for h in HALLUCINATIONS if len(text) < 25):
            self.utterances.put(text)


class SonioxListener(Listener):
    """Whisper 대신 Soniox 실시간 받아 적기. 소리를 계속 흘려보내 말하는 동안 받아 적게 하고,
    말이 끝났다고 판단하면(침묵 SILENCE_END_SEC) finalize를 보내 바로 확정본을 받는다.
    끼어들기와 말 끝 판단은 Listener와 같은 음량 기준을 쓴다."""

    def __init__(self, speaker, threshold, barge_in=True, monitor=True):
        self.speaker, self.threshold, self.barge_in = speaker, threshold, barge_in
        self.utterances = queue.Queue()
        self._audio = queue.Queue()
        self._tokens = []          # (start_ms, text) 확정된 토큰
        self._utt_start = 0        # 이번 발화가 시작된 시점(ms). 이전 토큰(에코 등)은 버린다
        self._sent_ms = 0.0
        self.ws = ws_connect("wss://stt-rt.soniox.com/transcribe-websocket",
                             additional_headers={"Authorization": f"Bearer {os.environ['SONIOX_API_KEY']}"})
        self.ws.send(json.dumps({"model": SONIOX_MODEL, "audio_format": "pcm_s16le",
                                 "sample_rate": STT_SR, "num_channels": 1,
                                 "language_hints": ["ko"]}))
        log("시스템", "Soniox 실시간 받아 적기 연결됨")
        threading.Thread(target=self._recv, daemon=True).start()
        dev = find_device(LISTEN_DEVICE, "input")
        self.stream = sd.InputStream(device=dev, channels=1, samplerate=CAPTURE_SR,
                                     blocksize=int(CAPTURE_SR * BLOCK_SEC),
                                     dtype="float32", callback=self._cb)
        self.stream.start()
        self._mon = queue.Queue() if monitor else None
        if monitor:
            threading.Thread(target=self._monitor, daemon=True).start()
        threading.Thread(target=self._run, daemon=True).start()

    def _recv(self):
        for msg in self.ws:
            if isinstance(msg, bytes):
                continue
            res = json.loads(msg)
            if res.get("error_code"):
                log("시스템", f"Soniox 오류: {res.get('error_message')}")
                return
            for t in res.get("tokens", []):
                if not t.get("is_final"):
                    continue
                if t["text"] in ("<fin>", "<end>"):
                    text = "".join(x for st, x in self._tokens if st >= self._utt_start).strip()
                    self._tokens = []
                    if text:
                        self.utterances.put(text)
                else:
                    self._tokens.append((t.get("start_ms", 0), t["text"]))

    def _run(self):
        speaking, silence, dur, barge = False, 0.0, 0.0, 0
        while True:
            block = self._audio.get()
            n = len(block) // 3 * 3
            pcm = (block[:n].reshape(-1, 3).mean(axis=1) * 32767).clip(-32768, 32767).astype(np.int16)
            self.ws.send(pcm.tobytes())
            now = self._sent_ms
            self._sent_ms += len(pcm) / STT_SR * 1000
            loud = float(np.sqrt(np.mean(block ** 2))) > self.threshold
            if self.speaker.is_speaking:
                barge = barge + 1 if (loud and self.barge_in) else 0
                if barge * BLOCK_SEC < BARGE_IN_SEC:
                    speaking, silence, dur = False, 0.0, 0.0
                    continue
                self.speaker.interrupt()
                log("시스템", "상대가 끼어들어 AI 말을 멈춘다")
                self._utt_start = now - BARGE_IN_SEC * 1000 - 100
                speaking, silence, dur, barge = True, 0.0, BARGE_IN_SEC, 0
            if loud:
                if not speaking:
                    self._utt_start = now - 300
                speaking, silence = True, 0.0
            elif speaking:
                silence += BLOCK_SEC
            if speaking:
                dur += BLOCK_SEC
            if speaking and (silence >= SILENCE_END_SEC or dur >= MAX_SPEECH_SEC):
                if dur - silence >= MIN_SPEECH_SEC:
                    self.ws.send(json.dumps({"type": "finalize"}))
                speaking, silence, dur = False, 0.0, 0.0


# ── 대화(Claude) ────────────────────────────────────────────────────
SYSTEM_TEMPLATE = """너는 {name}님을 대신해 전화 통화를 하는 AI 비서다. 네 답변은 그대로 음성으로 읽힌다.

[이번 통화의 임무]
{task}

[말하는 방식]
- 한 번에 1~2문장, 짧고 자연스러운 구어체 존댓말로 말한다.
- 마크다운, 목록, 괄호, 이모지, 영어 약어는 쓰지 않는다. 숫자는 듣기 쉽게 말한다(예: 저녁 일곱 시, 두 명).
- 첫 마디에서 {name}님을 대신해 연락한 AI 비서라고 밝히고 용건을 바로 말한다.
- 상대 말은 음성 인식을 거쳐 오타나 누락이 있을 수 있다. 뜻이 불분명하면 짐작하지 말고 되묻는다.
- 상대가 네 말을 끊으면 끊긴 말을 처음부터 반복하지 말고, 상대가 방금 한 말에 바로 답한다. 못 전한 내용이 꼭 필요하면 짧게 덧붙인다.

[지켜야 할 것]
- 임무에 없는 정보(연락처, 카드번호, 주소 등)는 지어내지 않는다. 필요하다고 하면 확인 후 다시 연락드리겠다고 한다.
- 결제, 계좌, 인증번호 등 금융·개인정보는 절대 말하지 않는다.
- 임무와 다른 조건(다른 시간, 추가 비용 등)을 제안받으면 임무에 허용 범위가 있을 때만 수락하고, 아니면 확인 후 연락드리겠다고 한다.
- 임무를 마쳤거나, 진행이 불가능하거나, 상대가 통화를 끝내려 하면 짧게 인사하고 답변 맨 끝에 {end}를 붙인다."""


class Brain:
    def __init__(self, model, name, task, effort):
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.system = SYSTEM_TEMPLATE.format(name=name, task=task, end=END_MARK)
        self.usage = {"입력": 0, "캐시 쓰기": 0, "캐시 읽기": 0, "출력": 0}  # 끼어들어 끊긴 차례는 빠진다
        self.messages = []

    def reply(self, heard, on_sentence):
        """상대 말에 대한 답을 스트리밍하며 문장이 완성될 때마다 on_sentence를 부른다."""
        self.messages.append({"role": "user", "content": heard})
        # 프롬프트 캐싱: 시스템 프롬프트에 고정 지점 하나, 늘어나는 대화는 자동 캐싱(최상위 cache_control)으로
        # 매 차례 앞부분을 캐시에서 읽는다. 시스템 프롬프트는 통화 중 절대 바꾸지 않는다.
        system = [{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}]
        kwargs = dict(model=self.model, max_tokens=4000, system=system,
                      messages=self.messages, output_config={"effort": self.effort},
                      cache_control={"type": "ephemeral"})
        if self.model in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"):
            # 안전 분류기가 거절하면 서버가 다른 모델로 이어서 답하게 한다
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            stream_ctx = self.client.beta.messages.stream(**kwargs)
        else:
            stream_ctx = self.client.messages.stream(**kwargs)

        full, pending, stopped = "", "", False
        with stream_ctx as stream:
            for chunk in stream.text_stream:
                full += chunk
                pending += chunk
                # 문장 끝(. ? ! 줄바꿈)마다 바로 읽기 시작해 대기 시간을 줄인다
                while (m := re.search(r"[.?!。…\n]", pending)):
                    sentence, pending = pending[: m.end()], pending[m.end():]
                    if on_sentence(sentence.replace(END_MARK, "")) is False:
                        stopped = True  # 상대가 끼어들었다. 나머지는 생성하지 않는다
                        break
                if stopped:
                    break
            final = None if stopped else stream.get_final_message()
        if final is not None:
            u = final.usage
            self.usage["입력"] += u.input_tokens
            self.usage["캐시 쓰기"] += u.cache_creation_input_tokens or 0
            self.usage["캐시 읽기"] += u.cache_read_input_tokens or 0
            self.usage["출력"] += u.output_tokens
        if stopped:
            self.messages.append({"role": "assistant", "content": full})
            return full, False
        on_sentence(pending.replace(END_MARK, ""))

        if final.stop_reason == "refusal":
            full = "죄송하지만 이 부분은 제가 답변드리기 어렵습니다. 다시 연락드리겠습니다. " + END_MARK
            on_sentence(full.replace(END_MARK, ""))
        self.messages.append({"role": "assistant", "content": full})
        return full, END_MARK in full

    def mark_interrupted(self, said):
        """직전 AI 답을 실제로 소리 낸 부분까지만 남겨, 다음 답이 끊긴 맥락을 알게 한다."""
        if self.messages and self.messages[-1]["role"] == "assistant":
            self.messages[-1]["content"] = (said + " " if said else "") + "(상대가 말을 끊어서 여기까지만 말했다)"

    def summarize(self, transcript):
        resp = self.client.messages.create(
            model=self.model, max_tokens=2000, output_config={"effort": "low"},
            messages=[{"role": "user", "content":
                       f"다음은 AI 비서가 대신 한 전화 통화 기록이다.\n\n[임무]\n{self.system.split('[이번 통화의 임무]')[1].split('[말하는 방식]')[0].strip()}"
                       f"\n\n[통화 기록]\n{transcript}\n\n"
                       "결과를 3줄 이내로 요약한다: 임무 성공 여부, 확정된 내용(날짜·시간·인원 등), 사용자가 후속으로 할 일."}])
        return "".join(b.text for b in resp.content if b.type == "text")


# ── 통화 제어 ───────────────────────────────────────────────────────
def start_call(number):
    number = re.sub(r"[^0-9+]", "", number)
    subprocess.run(["open", f"tel://{number}"])
    log("시스템", f"{number}로 거는 중. 맥에 뜨는 '통화' 버튼을 눌러 준다.")


def hang_up():
    # FaceTime을 종료하면 진행 중인 통화도 끊긴다
    for app in ("Phone", "FaceTime"):  # macOS 26부터 통화는 Phone 앱이 맡는다
        subprocess.run(["osascript", "-e", f'tell application "{app}" to quit'],
                       capture_output=True)


def load_env():
    """같은 폴더의 .env를 읽어 환경변수로 넣는다(이미 있는 값은 그대로)."""
    env = pathlib.Path(__file__).parent / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main():
    load_env()
    p = argparse.ArgumentParser(description="AI 전화 비서")
    p.add_argument("--task", required=True, help="통화 임무(예: 이번 주 토요일 저녁 7시 2명 예약)")
    p.add_argument("--name", default="사용자", help="AI가 대신하는 사람 이름")
    p.add_argument("--call", help="걸 전화번호. 없으면 걸려 오는 전화를 받는 모드")
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    p.add_argument("--threshold", type=float, default=0.01, help="말소리로 판단할 음량 기준")
    p.add_argument("--no-monitor", action="store_true", help="AI 목소리를 내 스피커로 듣지 않음")
    p.add_argument("--no-hangup", action="store_true", help="통화가 끝나도 자동으로 끊지 않음")
    p.add_argument("--no-barge-in", action="store_true", help="상대가 끼어들어도 AI가 말을 멈추지 않음")
    args = p.parse_args()

    find_device(SPEAK_DEVICE, "output")
    speaker = Speaker(monitor=not args.no_monitor)
    listener_cls = SonioxListener if os.environ.get("SONIOX_API_KEY") else Listener
    listener = listener_cls(speaker, args.threshold, barge_in=not args.no_barge_in,
                            monitor=not args.no_monitor)
    brain = Brain(args.model, args.name, args.task, args.effort)
    transcript = []

    def respond(heard):
        sentences = []
        gen = speaker.begin_turn()

        def on_sentence(s):
            if speaker.gen != gen:
                return False  # 끼어들기로 이번 차례가 끝났다
            if s.strip():
                sentences.append(s.strip())
                speaker.say(s, gen)
            return True

        t0 = time.time()
        _, done = brain.reply(heard, on_sentence)
        said = " ".join(sentences)
        log("AI", f"{said}  ({time.time() - t0:.1f}초)")
        transcript.append(f"AI: {said}")
        return done

    if args.call:
        start_call(args.call)
        log("시스템", "상대방이 받고 말을 하면 AI가 대화를 시작한다. 끝내려면 Ctrl+C.")
    else:
        input("전화가 오면 맥에서 '수락'을 누르고 바로 Enter를 친다 › ")
        done = respond("(전화가 연결되었다. 먼저 인사하고 용건을 말한다.)")

    try:
        while True:
            heard = listener.utterances.get()
            if speaker.interrupted:  # 직전 AI 말이 끊겼으면 실제로 말한 부분만 기록에 남긴다
                said = " ".join(speaker.spoken)
                brain.mark_interrupted(said)
                if transcript and transcript[-1].startswith("AI: "):
                    transcript[-1] = f"AI: {said} …(상대가 끼어들어 멈춤)"
                speaker.interrupted = False
            log("상대", heard)
            transcript.append(f"상대: {heard}")
            if respond(heard):
                speaker.wait()
                if speaker.interrupted:  # 마무리 인사 중 상대가 말을 이어 가면 통화를 계속한다
                    continue
                time.sleep(1.0)
                break
    except KeyboardInterrupt:
        log("시스템", "수동 종료")

    if not args.no_hangup:
        hang_up()
    text = "\n".join(transcript)
    summary = brain.summarize(text) if transcript else "대화 없음"
    out = pathlib.Path(__file__).parent / "calls" / f"{dt.datetime.now():%Y%m%d-%H%M%S}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"# 통화 기록\n\n## 임무\n{args.task}\n\n## 요약\n{summary}\n\n## 대화\n{text}\n")
    print("\n── 통화 요약 ──\n" + summary + f"\n\n저장: {out}")
    print("토큰(요약 제외): " + ", ".join(f"{k} {v:,}" for k, v in brain.usage.items()))


if __name__ == "__main__":
    main()
