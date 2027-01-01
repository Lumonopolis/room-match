from __future__ import annotations

import base64
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from room_match.dsp import match_adr
from room_match.io import load_wav, save_wav

PLUGIN_BUILD = ROOT / "plugin" / "build"
PLUGINS_DIR = PLUGIN_BUILD / "plugins"
CPP_TEST = PLUGIN_BUILD / "room_match_cpp_test"
REAPER_BIN = Path("/Applications/REAPER.app/Contents/MacOS/REAPER")


def main() -> None:
    assert CPP_TEST.exists(), f"Missing {CPP_TEST}; build plugin first"
    assert (PLUGINS_DIR / "RoomMatch.clap").exists(), "Missing RoomMatch.clap"
    assert (PLUGINS_DIR / "RoomMatch.vst3").exists(), "Missing RoomMatch.vst3"

    results: dict = {}

    # 1. Core DSP + PartitionedConvolver + Online RLS-WPE (latency & real reverb suppression)
    u = subprocess.run([str(CPP_TEST)], check=True, capture_output=True, text=True)
    print(u.stdout.strip())
    results["cpp_unit"] = u.stdout.strip().splitlines()

    with tempfile.TemporaryDirectory(prefix="rm_reaper_verify_") as td_s:
        td = Path(td_s)
        ref_wav = td / "ref.wav"
        adr_wav = td / "adr.wav"
        # Use primary-verified CC-BY-4.0 Lecture Hall + boxy small-room pickup audio (48 kHz)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(ROOT / "web/public/demos/adr_ref.mp3"), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s24le", str(ref_wav)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(ROOT / "web/public/demos/adr_adr.mp3"), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s24le", str(adr_wav)],
            check=True,
            capture_output=True,
        )

        # 2. Direct C++ <-> Python parity check (with active De-Room = 1.0 on boxy pickup!)
        p_out = subprocess.run(
            [str(CPP_TEST), "cpp-parity-dump", str(ref_wav), str(adr_wav)],
            check=True,
            capture_output=True,
            text=True,
        )
        cpp_p = json.loads(p_out.stdout.strip())
        ref_py, _ = load_wav(ref_wav, target_sr=48000)
        adr_py, _ = load_wav(adr_wav, target_sr=48000)
        py_deroom = match_adr(ref_py, adr_py, sr=48000, room_tone_duration_s=12.0, deroom_strength=1.0, deroom_auto=True)
        py_m_rms = float(np.sqrt(np.mean(py_deroom.matched_audio ** 2)))
        rt60_err = abs(cpp_p["rt60"] - py_deroom.profile.rt60_speech_mean)
        drr_err = abs(cpp_p["drr"] - py_deroom.profile.drr_db)
        c50_err = abs(cpp_p["c50"] - py_deroom.profile.c50_db)
        swpe_err = abs(cpp_p["source_wpe_db"] - py_deroom.source_wpe_db)
        rms_diff_db = abs(20.0 * np.log10((cpp_p["matched_rms"] + 1e-12) / (py_m_rms + 1e-12)))
        assert rt60_err < 0.015, f"C++<->Py RT60 drift {rt60_err}"
        assert drr_err < 0.08, f"C++<->Py DRR drift {drr_err}"
        assert c50_err < 0.08, f"C++<->Py C50 drift {c50_err}"
        assert swpe_err < 0.15, f"C++<->Py source_wpe_db drift {swpe_err}"
        assert cpp_p["deroom_applied"] > 0.8 and py_deroom.deroom_applied > 0.8, "Expected De-Room active on boxy pickup"
        assert rms_diff_db < 0.35, f"C++<->Py matched RMS drift {rms_diff_db:.3f} dB"
        results["cpp_vs_python_parity_48k_deroom"] = {
            "rt60_diff_s": round(rt60_err, 5),
            "drr_diff_db": round(drr_err, 4),
            "c50_diff_db": round(c50_err, 4),
            "source_wpe_diff_db": round(swpe_err, 4),
            "deroom_applied_cpp": round(cpp_p["deroom_applied"], 3),
            "deroom_applied_py": round(py_deroom.deroom_applied, 3),
            "matched_rms_diff_db": round(rms_diff_db, 4),
            "cpp_solve_ms": cpp_p["solve_ms"],
        }

        # 3. Direct CLAP host + Corrupt State + Continuous EQ + Online WPE + Cocoa GUI + Sidechain + ARA2 Mono
        clap_bin = PLUGINS_DIR / "RoomMatch.clap" / "Contents" / "MacOS" / "RoomMatch"
        c_out = subprocess.run(
            [str(CPP_TEST), "clap-host-verify", str(clap_bin), str(ref_wav), str(adr_wav), str(td / "clap_direct.wav")],
            check=True,
            capture_output=True,
            text=True,
        )
        print(c_out.stdout.strip())
        results["clap_host_verify"] = c_out.stdout.strip()

        # 3b. Direct Steinberg VST3 host learned verification (IComponent::setState + IAudioProcessor::process!)
        vst3_bin = PLUGINS_DIR / "RoomMatch.vst3" / "Contents" / "MacOS" / "RoomMatch"
        v_out = subprocess.run(
            [str(CPP_TEST), "vst3-host-verify", str(vst3_bin), str(ref_wav), str(adr_wav)],
            check=True,
            capture_output=True,
            text=True,
        )
        print(v_out.stdout.strip())
        results["vst3_host_verify"] = v_out.stdout.strip()

        # 4. Native Apple AudioToolbox AUv2 + ARA2 verification (macOS)
        au_bin = PLUGINS_DIR / "RoomMatch.component" / "Contents" / "MacOS" / "RoomMatch"
        if sys.platform == "darwin" and au_bin.exists():
            a_out = subprocess.run(
                [str(CPP_TEST), "auv2-host-verify", str(au_bin)],
                check=True,
                capture_output=True,
                text=True,
            )
            print(a_out.stdout.strip())
            results["auv2_host_verify"] = a_out.stdout.strip()

        # 5. Build exact RMM4 state chunks (dry parity + active Online WPE boxy state)
        state_bin = td / "state.bin"
        cpp_wav = td / "cpp_matched.wav"
        st_out = subprocess.run(
            [str(CPP_TEST), "build-state", str(ref_wav), str(adr_wav), str(state_bin), str(cpp_wav), "0.0"],
            check=True,
            capture_output=True,
            text=True,
        )
        print(st_out.stdout.strip())

        state_wpe_bin = td / "state_wpe.bin"
        subprocess.run(
            [str(CPP_TEST), "build-state", str(ref_wav), str(adr_wav), str(state_wpe_bin), str(td / "cpp_wpe.wav"), "1.0"],
            check=True,
            capture_output=True,
            text=True,
        )
        py_res = match_adr(ref_py, adr_py, sr=48000, room_tone_duration_s=12.0, deroom_strength=0.0)
        cpp_x, _ = load_wav(cpp_wav, target_sr=48000)

        # 6. Live REAPER 7.79 verification (isolated cfgfile pointing to built plugins!)
        if REAPER_BIN.exists():
            rcfg = td / "reaper_cfg"
            rcfg.mkdir()
            user_reaper = Path.home() / "Library" / "Application Support" / "REAPER"
            ini_src = user_reaper / "reaper.ini"
            ini_dst = rcfg / "reaper.ini"
            if ini_src.exists():
                txt = ini_src.read_text(errors="ignore")
                txt = re.sub(r"^vstpath_arm64=.*", "", txt, flags=re.M)
                txt = re.sub(
                    r"(?i)^\[reaper\]",
                    f"[reaper]\nvstpath_arm64={PLUGINS_DIR}\nclap_path_macos-aarch64={PLUGINS_DIR}\nau_enable=0\nrenderclosewhendone=20",
                    txt,
                    count=1,
                    flags=re.M,
                )
                ini_dst.write_text(txt)
            else:
                ini_dst.write_text(
                    f"[reaper]\nvstpath_arm64={PLUGINS_DIR}\nclap_path_macos-aarch64={PLUGINS_DIR}\nau_enable=0\nrenderclosewhendone=20\n"
                )
            for aux in ("reaper-license.rk", "reaper-reginfo2.ini"):
                if (user_reaper / aux).exists():
                    shutil.copy2(user_reaper / aux, rcfg / aux)

            raw_state = state_bin.read_bytes()
            b64 = base64.b64encode(raw_state).decode("ascii")
            b64_lines = "\n".join("        " + b64[i : i + 128] for i in range(0, len(b64), 128))
            out_dir = td / "reaper_out"
            out_dir.mkdir()
            env = os.environ.copy()
            env["CLAP_PATH"] = str(PLUGINS_DIR)

            # 6a. REAPER CLAP render with exact RMM4 state (dry zero-latency parity)
            batch_clap = td / "batch_clap.txt"
            batch_clap.write_text(
                f"""{adr_wav}
<CONFIG
  OUTPATH "{out_dir}"
  OUTPATTERN "reaper_clap"
  SRATE 48000
  NCH 2
  USEFX 1
  <FXCHAIN
    BYPASS 0 0 0
    <CLAP "CLAP: Room Match (Lumonopolis)" "com.lumonopolis.room-match" ""
      <STATE
{b64_lines}
      >
    >
    WAK 0 0
  >
  <OUTFMT
    ZXZhdxgAAQ==
  >
>
"""
            )
            subprocess.run(
                [str(REAPER_BIN), "-newinst", "-nosplash", "-ignoreerrors", "-cfgfile", str(ini_dst), "-batchconvert", str(batch_clap)],
                env=env,
                timeout=30,
                capture_output=True,
                text=True,
                check=True,
            )
            reap_clap_x, sr_rc = load_wav(out_dir / "reaper_clap.wav", target_sr=48000)
            n = min(reap_clap_x.size, cpp_x.size, py_res.matched_audio.size)
            diff_rc = reap_clap_x[:n] - cpp_x[:n]
            snr_rc = float(10.0 * np.log10((np.sum(cpp_x[:n] ** 2) + 1e-18) / (np.sum(diff_rc ** 2) + 1e-18)))
            max_err_rc = float(np.max(np.abs(diff_rc)))
            py_reaper_rms_db = float(
                20.0
                * np.log10(
                    (np.sqrt(np.mean(reap_clap_x[:n] ** 2)) + 1e-12)
                    / (np.sqrt(np.mean(py_res.matched_audio[:n] ** 2)) + 1e-12)
                )
            )
            assert snr_rc > 120.0 and max_err_rc < 1e-5, f"REAPER CLAP parity failed: SNR={snr_rc:.2f} dB"
            assert abs(py_reaper_rms_db) < 0.35, f"REAPER vs Python RMS diff too high: {py_reaper_rms_db:.3f} dB"

            # Verify REAPER scanned BOTH RoomMatch.clap and RoomMatch.vst3 cleanly
            clap_ini = (rcfg / "reaper-clap-macos-aarch64.ini").read_text(errors="ignore")
            vst_ini = (rcfg / "reaper-vstplugins_arm64.ini").read_text(errors="ignore")
            assert "com.lumonopolis.room-match" in clap_ini, "REAPER did not index RoomMatch.clap"
            assert "RoomMatch.vst3" in vst_ini, "REAPER did not index RoomMatch.vst3"

            # 6b. REAPER CLAP render with active Online RLS-WPE De-Room state (deroom=1.0, gate=1.0)
            b64_wpe = base64.b64encode(state_wpe_bin.read_bytes()).decode("ascii")
            b64_wpe_lines = "\n".join("        " + b64_wpe[i : i + 128] for i in range(0, len(b64_wpe), 128))
            batch_clap_wpe = td / "batch_clap_wpe.txt"
            batch_clap_wpe.write_text(
                f"""{adr_wav}
<CONFIG
  OUTPATH "{out_dir}"
  OUTPATTERN "reaper_clap_wpe"
  SRATE 48000
  NCH 2
  USEFX 1
  <FXCHAIN
    BYPASS 0 0 0
    <CLAP "CLAP: Room Match (Lumonopolis)" "com.lumonopolis.room-match" ""
      <STATE
{b64_wpe_lines}
      >
    >
    WAK 0 0
  >
  <OUTFMT
    ZXZhdxgAAQ==
  >
>
"""
            )
            subprocess.run(
                [str(REAPER_BIN), "-newinst", "-nosplash", "-ignoreerrors", "-cfgfile", str(ini_dst), "-batchconvert", str(batch_clap_wpe)],
                env=env,
                timeout=30,
                capture_output=True,
                text=True,
                check=True,
            )
            reap_wpe_x, _ = load_wav(out_dir / "reaper_clap_wpe.wav", target_sr=48000)
            assert reap_wpe_x.size == reap_clap_x.size and np.all(np.isfinite(reap_wpe_x))
            wpe_diff_rms = float(np.sqrt(np.mean((reap_wpe_x[:n] - adr_py[:n]) ** 2)))
            assert wpe_diff_rms > 0.01, "REAPER CLAP Online-WPE render did not process audio"

            # 6c. REAPER VST3 instantiation & smoke render (learned VST3 parity verified in step 3b via IComponent::setState)
            batch_vst3 = td / "batch_vst3.txt"
            batch_vst3.write_text(
                f"""{adr_wav}
<CONFIG
  OUTPATH "{out_dir}"
  OUTPATTERN "reaper_vst3"
  SRATE 48000
  NCH 2
  USEFX 1
  <FXCHAIN
    BYPASS 0 0 0
    <VST "VST3: Room Match (Lumonopolis)" RoomMatch.vst3 0 "" 753221174{{B1DEEFBE69DA517BB2FF285EC93D513E}} ""
    >
    WAK 0 0
  >
  <OUTFMT
    ZXZhdxgAAQ==
  >
>
"""
            )
            subprocess.run(
                [str(REAPER_BIN), "-newinst", "-nosplash", "-ignoreerrors", "-cfgfile", str(ini_dst), "-batchconvert", str(batch_vst3)],
                env=env,
                timeout=30,
                capture_output=True,
                text=True,
                check=True,
            )
            reap_vst3_x, _ = load_wav(out_dir / "reaper_vst3.wav", target_sr=48000)
            assert reap_vst3_x.size == reap_clap_x.size and np.all(np.isfinite(reap_vst3_x))

            listen_env = os.environ.get("RM_LISTEN_OUT")
            if listen_env:
                listen_mp3 = Path(listen_env)
                listen_mp3.parent.mkdir(parents=True, exist_ok=True)
                half_r = ref_py.size // 2
                splice_reaper = np.concatenate([ref_py[:half_r], reap_clap_x, ref_py[half_r:]])
                tmp_w = td / "splice_reaper.wav"
                save_wav(tmp_w, splice_reaper, sample_rate=48000, bit_depth=24)
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(tmp_w), "-codec:a", "libmp3lame", "-b:a", "192k", str(listen_mp3)],
                    check=True,
                    capture_output=True,
                )

            results["reaper"] = {
                "clap_indexed": True,
                "vst3_indexed": True,
                "clap_render_sr": sr_rc,
                "clap_render_samples": int(reap_clap_x.size),
                "clap_vs_cpp_cli_snr_db": round(snr_rc, 2),
                "clap_vs_cpp_cli_max_err": float(f"{max_err_rc:.3e}"),
                "clap_online_wpe_render_ok": True,
                "clap_online_wpe_diff_rms": round(wpe_diff_rms, 4),
                "vst3_reaper_smoke_ok": True,
                "py_vs_reaper_rms_db_diff": round(py_reaper_rms_db, 3),
            }

    if "--save" in sys.argv:
        out_p = Path(sys.argv[sys.argv.index("--save") + 1])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
