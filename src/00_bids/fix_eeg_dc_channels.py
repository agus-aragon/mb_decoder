# %%
# ########################## Fix EEG DC-coupled channels ######################### #
## BrainVision Recorder template error: in some subjects a channel (FC1 in       ##
## sub-001, sub-002, sub-003) was recorded with "Low Cutoff [s] = DC" instead of  ##
## 10 s like the rest. The signal is not saturated, so instead of dropping the    ##
## channel we apply in software the same 1st-order RC high-pass the amplifier     ##
## applies to the other channels (time constant 10 s -> fc = 1/(2*pi*10) ~0.016   ##
## Hz) and update the .vhdr. Affected channels are detected from the .vhdr, and   ##
## once fixed the .vhdr says 10, so re-running the script does nothing.           ##
####################################################################################
#%%
import json
import subprocess
import numpy as np
from pathlib import Path
from scipy.signal import bilinear, lfilter, lfilter_zi

data_path = Path("/data/project/mb_decoder/data/bids/mb_decoder")
time_constant = 10.0  # s, hardware low cutoff of the correctly recorded channels


def find_dc_channels(vhdr_file):
    """Return [(line_idx, ch_idx, ch_name)] of channels with Low Cutoff = DC."""
    lines = vhdr_file.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if "Low Cutoff [s]" in l) + 1
    dc_channels = []
    for i in range(start, len(lines)):
        fields = lines[i].split()
        if not fields:
            break
        if fields[5] == "DC":
            dc_channels.append((i, int(fields[0]) - 1, fields[1]))
    return dc_channels


# %% Fix every task file with DC-coupled channels
for vhdr_file in sorted(data_path.glob("sub-*/eeg/sub-*_task-*_eeg.vhdr")):
    dc_channels = find_dc_channels(vhdr_file)
    if not dc_channels:
        continue
    print(f"{vhdr_file.name}: DC channels {[name for _, _, name in dc_channels]}")

    header = vhdr_file.read_text(encoding="utf-8")
    assert "BinaryFormat=INT_16" in header and "DataOrientation=MULTIPLEXED" in header
    n_chans = int(header.split("NumberOfChannels=")[1].split()[0])
    sfreq = 1e6 / float(header.split("SamplingInterval=")[1].split()[0])

    # Analog RC high-pass H(s) = s / (s + 1/tau), discretized (bilinear)
    b, a = bilinear([1.0, 0.0], [1.0, 1.0 / time_constant], fs=sfreq)

    # .eeg is a datalad annex symlink -> unlock it before writing
    eeg_file = vhdr_file.with_suffix(".eeg")
    if eeg_file.is_symlink():
        subprocess.run(["datalad", "unlock", str(eeg_file)], cwd=data_path, check=True)

    data = np.memmap(eeg_file, dtype=np.int16, mode="r+").reshape(-1, n_chans)
    for _, ch_idx, _ in dc_channels:
        x = data[:, ch_idx].astype(np.float64)
        y, _ = lfilter(b, a, x, zi=lfilter_zi(b, a) * x[0])  # start without step
        data[:, ch_idx] = np.clip(np.round(y), -32768, 32767).astype(np.int16)
    data.flush()
    del data

    # Update header: DC -> 10 (same width, keeps column alignment)
    lines = header.splitlines(keepends=True)
    for line_idx, _, _ in dc_channels:
        lines[line_idx] = lines[line_idx].replace(" DC ", " 10 ", 1)
    vhdr_file.write_text("".join(lines), encoding="utf-8")

    # Document it in the sidecar
    json_file = vhdr_file.with_suffix(".json")
    sidecar = json.loads(json_file.read_text())
    sidecar["SoftwareFilters"] = {
        "RCHighPass": {
            "Channels": [name for _, _, name in dc_channels],
            "TimeConstant_s": time_constant,
            "Description": "Channel recorded DC-coupled by template error; 1st-order "
            "RC high-pass applied offline to match the hardware filter "
            "of the other channels (src/00_bids/fix_eeg_dc_channels.py).",
        }
    }
    json_file.write_text(json.dumps(sidecar, indent=2))

