"""Check the voice layer on this machine.

    python scripts/check_voice.py            # edge-tts for all 11 languages (free), Sarvam if a key is set
    python scripts/check_voice.py --sarvam   # also run Sarvam even if TTS_PROVIDER=edge (uses ~3 requests)

Writes sample audio to .cache/voice_check/ so you can listen to each voice.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config, voice  # noqa: E402

SAMPLES = {
    "Hindi": "नमस्ते, आपका ऑर्डर तैयार है।",
    "Marathi": "नमस्कार, तुमची ऑर्डर तयार आहे.",
    "Gujarati": "નમસ્તે, તમારો ઓર્ડર તૈયાર છે.",
    "Tamil": "வணக்கம், உங்கள் ஆர்டர் தயார்.",
    "Telugu": "నమస్కారం, మీ ఆర్డర్ సిద్ధంగా ఉంది.",
    "Kannada": "ನಮಸ್ಕಾರ, ನಿಮ್ಮ ಆರ್ಡರ್ ಸಿದ್ಧವಾಗಿದೆ.",
    "Malayalam": "നമസ്കാരം, നിങ്ങളുടെ ഓർഡർ തയ്യാറാണ്.",
    "Bengali": "নমস্কার, আপনার অর্ডার তৈরি।",
    "Odia": "ନମସ୍କାର, ଆପଣଙ୍କ ଅର୍ଡର ପ୍ରସ୍ତୁତ।",
    "Assamese": "নমস্কাৰ, আপোনাৰ অৰ্ডাৰ সাজু হৈছে।",
    "English": "Hello, your order is ready.",
}
OUT = ROOT / ".cache" / "voice_check"


def save(name: str, sp: voice.Speech) -> str:
    if not sp.audio_b64:
        return "-"
    ext = "wav" if sp.mime == "audio/wav" else "mp3"
    path = OUT / f"{name}.{ext}"
    path.write_bytes(base64.b64decode(sp.audio_b64))
    return str(path.relative_to(ROOT))


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sarvam", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"TTS_PROVIDER={config.TTS_PROVIDER}  STT_PROVIDER={config.STT_PROVIDER}  "
          f"SARVAM_API_KEY={'set' if config.SARVAM_API_KEY else 'not set'}\n")

    print("edge-tts (free dev voices; Odia always uses Sarvam because edge has no Odia voice):")
    bad = 0
    for lang, text in SAMPLES.items():
        sp = await voice.synthesize(text, lang, provider="edge")
        ok = sp.audio_b64 is not None
        bad += not ok
        note = f"  ({sp.fallback_reason})" if sp.fallback_reason else ""
        print(f"  {'OK  ' if ok else 'FAIL'} {lang:<10} {sp.voice or '-':<24} {save('edge_' + lang, sp)}{note}")

    if config.SARVAM_API_KEY and (args.sarvam or config.TTS_PROVIDER == "sarvam" or config.STT_PROVIDER == "sarvam"):
        print("\nSarvam (uses a few credits):")
        for lang in ("Hindi", "Malayalam"):
            sp = await voice.synthesize(SAMPLES[lang], lang, provider="sarvam")
            ok = sp.provider == "sarvam"
            bad += not ok
            print(f"  {'OK  ' if ok else 'FAIL'} TTS {lang:<10} {sp.voice or '-':<28} {save('sarvam_' + lang, sp)}"
                  f"{'  (' + sp.fallback_reason + ')' if sp.fallback_reason else ''}")
            if lang == "Hindi" and ok:
                try:
                    t = await voice.transcribe(base64.b64decode(sp.audio_b64), "hindi.wav", "audio/wav")
                    print(f"  OK   STT round-trip: '{t.text}'  lang={t.language_code}  "
                          f"asr_confidence={t.asr_confidence} ({t.confidence_source})")
                except Exception as exc:  # noqa: BLE001
                    bad += 1
                    print(f"  FAIL STT: {exc}")
    else:
        print("\nSarvam skipped (no SARVAM_API_KEY, or pass --sarvam).")

    print(f"\nApprox. Sarvam spend this run: Rs {voice.usage()['sarvam_inr_est']:.2f}")
    print(f"\nSamples saved in {OUT.relative_to(ROOT)}. "
          + ("All good." if not bad else f"{bad} problem(s) above. Text still shows in the console when audio fails."))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
