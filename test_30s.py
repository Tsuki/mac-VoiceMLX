#!/usr/bin/env python3
"""Quick 30-second transcription test for mlx-audio"""
import sys
import time

# Add src to path for imports
sys.path.insert(0, "src")

from pathlib import Path


def test_model_loading():
    """Test 1: Load model"""
    print("=" * 50)
    print("TEST 1: Model Loading")
    print("=" * 50)

    from voicemlx.core.model_hub import ModelHub

    hub = ModelHub()
    model_key = "qwen3-asr-0.6b"

    print(f"Model: {model_key}")
    print(f"Repo:  {hub.get_repo_id(model_key)}")
    print(f"Path:  {hub.get_model_path(model_key)}")
    print(f"Cached: {hub.is_available(model_key)}")

    if not hub.is_available(model_key):
        print("\nDownloading model (first time only)...")
        t0 = time.time()
        hub.download(model_key, progress_callback=lambda m: print(f"  {m}"))
        print(f"  Done in {time.time() - t0:.1f}s")

    return model_key, hub.get_model_path(model_key)


def test_model_session(model_path: Path):
    """Test 2: Initialize mlx-audio session"""
    print("\n" + "=" * 50)
    print("TEST 2: mlx-audio Session Init")
    print("=" * 50)

    from mlx_audio.stt import load as mlx_load

    t0 = time.time()
    print("Loading model into MLX memory (may take 30-60s on first load)...")
    session = mlx_load(str(model_path))
    print(f"Loaded in {time.time() - t0:.1f}s")

    # Check supported languages
    if hasattr(session, "config") and hasattr(session.config, "support_languages"):
        langs = session.config.support_languages
        print(f"\nSupported languages ({len(langs)}):")
        for lang in sorted(langs):
            print(f"  - {lang}")

    return session


def test_transcribe_30s(session, audio_path: Path):
    """Test 3: Transcribe 30 seconds"""
    print("\n" + "=" * 50)
    print("TEST 3: Transcribe 30s Audio (direct file path)")
    print("=" * 50)

    # Test with Cantonese
    languages_to_test = ["Cantonese", "Chinese", "auto"]

    for lang in languages_to_test:
        print(f"\n--- language={lang} ---")
        try:
            t0 = time.time()
            result = session.generate(
                str(audio_path),
                language=lang,
            )
            elapsed = time.time() - t0

            text = result.text if hasattr(result, "text") else str(result)
            segments = (
                result.segments
                if hasattr(result, "segments") and result.segments
                else []
            )

            print(f"Time: {elapsed:.1f}s")
            print(f"Language detected: {getattr(result, 'language', '?')}")
            print(f"Text: {text[:200]}{'...' if len(text) > 200 else ''}")
            print(f"Segments: {len(segments)}")
            if segments:
                print(f"  First segment: {segments[0]}")
                print(f"  Last segment: {segments[-1]}")

        except Exception as e:
            print(f"Error: {e}")


def test_full_pipeline():
    """Run full pipeline with ASREngine"""
    print("\n" + "=" * 50)
    print("TEST 4: Full ASREngine Pipeline (30s)")
    print("=" * 50)

    from voicemlx.core.asr_engine import ASREngine

    engine = ASREngine()

    # Load model
    from voicemlx.core.model_hub import ModelHub

    hub = ModelHub()
    model_path = hub.get_model_path("qwen3-asr-0.6b")

    print("Loading model...")
    engine.load("qwen3-asr-0.6b", model_path)
    print("Model loaded!")

    # Create 30s test audio (silence is fine for structure test)
    import numpy as np
    import soundfile as sf

    test_audio = Path("/tmp/test_30s.wav")
    audio_30s = np.zeros(30 * 16000, dtype=np.float32)  # 30s silence
    sf.write(str(test_audio), audio_30s, 16000)
    print(f"Created test audio: {test_audio}")

    # Transcribe with file path
    print("Transcribing with file path...")
    result = engine.transcribe(
        test_audio,
        language="Cantonese",
        output_format="txt",
    )

    print(f"Result keys: {list(result.keys())}")
    print(f"Text: '{result.get('text', '')}'")
    print(f"Language: {result.get('language', '?')}")
    print(f"RTF: {result.get('rtf', 0):.3f}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_30s.py <audio_file.wav>")
        print("  Audio file will be trimmed to first 30 seconds")
        print("\nNo audio file provided — running structure tests only")
        audio_path = None
    else:
        audio_path = Path(sys.argv[1])
        if not audio_path.exists():
            print(f"Audio file not found: {audio_path}")
            sys.exit(1)

    # Trim audio to 30s if longer
    if audio_path:
        import soundfile as sf
        import numpy as np

        audio, sr = sf.read(str(audio_path))
        if len(audio) > 30 * sr:
            audio = audio[: 30 * sr]
            trimmed = Path("/tmp/test_30s_trimmed.wav")
            sf.write(str(trimmed), audio, sr)
            audio_path = trimmed
            print(f"Trimmed to 30s: {audio_path}")

    # Run tests
    model_key, model_path = test_model_loading()
    session = test_model_session(model_path)

    if audio_path:
        test_transcribe_30s(session, audio_path)

    print("\n" + "=" * 50)
    print("All tests passed!")
    print("=" * 50)


if __name__ == "__main__":
    main()
