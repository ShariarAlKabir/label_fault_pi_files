# Running the ConvNeXt PairNet backbone on the 5090 instead of the Pi

The Pi 4 is not slow at this app in general — it is slow at exactly one thing.
Measured on this Pi (onnxruntime 1.29.0, fp32, 4 threads):

| stage | cost | how often |
|---|---|---|
| `encode_golden` | **5.8 s** | once per golden |
| `score_pair` | **7.1 s** | **per detected label** |

A frame with four labels therefore spends ~28 s inside the ConvNeXt backbone.
YOLO cropping and the ResNet50 classifier are small change next to that, so
only PairNet moves to the GPU; everything else stays on the Pi and the app
still runs with no network at all.

## What was added (nothing existing was modified)

| file | runs on | what it is |
|---|---|---|
| `app21_onnx.py` | Pi | copy of `app20_onnx.py` + the remote option |
| `pairnet_remote.py` | Pi | client; drop-in for `PairNetComparator` |
| `pairnet_server.py` | **5090** | Flask + CUDA inference server |
| `run_convnext_remote.sh` | Pi | launcher — **edit `PAIRNET_SERVER` in it** |

`app20_onnx.py` and `pairnet_onnx.py` are untouched. `pairnet_server.py`
deliberately *imports* `pairnet_onnx.py` rather than reimplementing it: that
file's `_windows()` reproduces the training preprocessing byte-for-byte, and
its own docstring warns that any drift there silently corrupts scores. Keeping
one copy on both machines is what guarantees the GPU scores what the Pi would
have scored. It overrides the hardcoded `CPUExecutionProvider` at construction
time instead of editing the file.

---

## Network state, verified from the Pi on 2026-10-05

| check | result |
|---|---|
| `ping 192.168.92.4` | **OK**, 0% loss, ~10 ms, TTL 62 (two router hops) |
| Pi interface | `wlan0` **2.4 GHz Wi-Fi**, 72 Mbit/s tx, -46 dBm; `eth0` unplugged |
| subnets | Pi `192.168.0.11/24`, 5090 `192.168.92.4/24` — different, but routed |
| 5090 port 8765 | **dropped (firewalled)** — must be opened, see step 1 |
| 5090 port 22 | *refused* — firewall permits it, but **no sshd is running** |
| Pi port 22 | listening, so the 5090 can `scp` files **from** the Pi |

Every port probed on the 5090 is dropped except 22, which is refused. That is a
default-DROP host firewall with one allow-rule for SSH. **Opening 8765 is a
required step, not an "if".**

Because nothing listens on the 5090's port 22, that machine's shell cannot be
reached from the Pi — the steps below have to be run at the 5090 itself.

---

## 1. On the 5090 box

### 1a. Open the port (confirmed necessary)

```bash
sudo ufw allow from 192.168.0.0/24 to any port 8765 proto tcp   # ufw
# or firewalld:
sudo firewall-cmd --permanent --add-rich-rule='rule family=ipv4 \
     source address=192.168.0.0/24 port port=8765 protocol=tcp accept'
sudo firewall-cmd --reload
```

The rule must allow the **Pi's** subnet `192.168.0.0/24`, which is not the
5090's own — traffic arrives routed, so a "local subnet only" rule will not
match it.

### 1b. Install and run

```bash
mkdir -p ~/pairnet && cd ~/pairnet
python3 -m venv venv && ./venv/bin/pip install -U pip
./venv/bin/pip install onnxruntime-gpu numpy pillow flask waitress
```

Copy five files over from the Pi (run this **on the 5090**, adjust the user):

```bash
scp buetfabric@192.168.0.11:/home/buetfabric/final_ui/k_fold_app17/{pairnet_server.py,pairnet_onnx.py,pairnet_encoder.onnx,pairnet_head.onnx,pairnet_meta.json} ~/pairnet/
```

Start it:

```bash
cd ~/pairnet && ./venv/bin/python pairnet_server.py --host 0.0.0.0 --port 8765
```

Expected on startup:

```
[pairnet-server] fp32  S=320 K=3  providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
[pairnet-server] warmup 820 ms
[pairnet-server] steady-state pair 6.4 ms
[pairnet-server] listening on 0.0.0.0:8765
```

**Check that `providers` line.** If `CUDAExecutionProvider` is missing the
server prints a loud warning and serves CPU inference — it will work and buy
you nothing. The RTX 5090 is Blackwell (sm_120), which needs a recent CUDA 12.8+
stack and an `onnxruntime-gpu` built with sm_120 kernels; a provider that fails
to load is almost always that, or a missing cuDNN. `nvidia-smi` and
`./venv/bin/python -c "import onnxruntime;print(onnxruntime.get_available_providers())"`
tell you which.

There is no authentication — this is a plain LAN appliance port. Keep it off
any interface facing outside the line's network.

### Optional: start it on boot

```ini
# /etc/systemd/system/pairnet.service      (set User= and the paths)
[Unit]
Description=PairNet GPU inference server
After=network-online.target

[Service]
User=YOUR_USER
WorkingDirectory=/home/YOUR_USER/pairnet
ExecStart=/home/YOUR_USER/pairnet/venv/bin/python pairnet_server.py --host 0.0.0.0 --port 8765
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

`sudo systemctl enable --now pairnet` — then `journalctl -u pairnet -f` for the log.
A restart is harmless: the Pi re-uploads the golden automatically on the next score.

---

## 2. On the Pi

Edit `PAIRNET_SERVER` at the top of `run_convnext_remote.sh` to the 5090's
address, then:

```bash
./run_convnext_remote.sh
```

It curls `/health` first and warns if the box is not answering. On the console
you should see:

```
[pairnet] remote backend ready at http://192.168.92.4:8765 (remote/fp32, S=320 K=3, ...)
```

Or set it in the UI with no restart: **SETTINGS > Compare > Server URL**, then
**Apply**. Leaving that field empty puts the backbone back on the Pi. The field
is saved to `settings.json`, and `LABEL_PAIRNET_REMOTE_URL` overrides it for one
run, the same way the other settings already behave.

The tab always shows which backend is actually live ("remote … (GPU)",
"remote … (server is on CPU!)", or "local CPU (this Pi)"), because *convnext is
on* and *convnext is on and fast* are very different states.

---

## 3. If the server dies mid-inspection

The run does not stall and does not silently swap models:

- the remaining detections are judged by the **local SSIM pipeline**
- the status line reads `Inspection complete — ON SSIM (PairNet server down)`
- the result text opens with
  `!! ConvNeXt PairNet UNAVAILABLE — these verdicts came from the SSIM pipeline,
  not the trained model.` plus the underlying error

The failure is latched for the rest of that frame so every detection is judged
the same way. Pressing **Apply** in SETTINGS > Compare re-probes the server.

Dropped keep-alive sockets are retried once, and a server restart (which
forgets the golden) is recovered transparently by re-uploading it — neither of
those surfaces as a degraded run.

---

## 4. What crosses the wire

- `GET /health` once at startup
- `PUT /golden/<sha256>` once per golden, ~1 MB, preceded by a `GET` that skips
  the upload if that server already holds it
- `POST /score?handle=<sha256>` per label: the candidate crop only

Crops are raw lossless `uint8` `.npy` (never JPEG — lossy compression would
perturb the exact pixel differences the model is asked to judge) and are capped
at the app's `MAX_DIM = 700`, so ~1 MB worst case. One `requests.Session` keeps
the connection alive across a frame's detections.

### Measured on this network

The Pi is on **2.4 GHz Wi-Fi** (`wlan0`, 72 Mbit/s tx, ~5 MB/s real) and the
5090 is two router hops away (10 ms RTT), so the wire is not free:

| transport | size | Pi encode | wire | total |
|---|---|---|---|---|
| `raw` | 676 KB | 1 ms | 155 ms | 156 ms |
| **`png`** (default) | **308 KB** | 41 ms | 82 ms | **122 ms** |

Both are lossless and score identically. Expect roughly **7.1 s -> ~0.15 s**
per label: ~45x, not the ~500x the raw GPU number alone would suggest.

**`eth0` on the Pi is present but unplugged.** Plugging it in is the single
biggest remaining win — on wired gigabit the wire cost drops to a few ms, and
you should then set `LABEL_PAIRNET_WIRE=raw` (or the `PAIRNET_WIRE` setting),
because there the 41 ms of PNG encoding is pure overhead.
