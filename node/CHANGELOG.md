# Änderungen in MyrmidLM

Neueste Version oben. Jede Version nennt, was sich für Sie ändert.

## 2.34.0 (2026-12-28)
- **Änderungen im Dashboard:** Unter „Version“ zeigt „Was ist neu“, was die verfügbare Version gegenüber der laufenden ändert, und die Änderungen der laufenden Version. Die ganze Liste steht in `node/CHANGELOG.md`.
- **Hilfe:** neuer Abschnitt „Festplatten und Modellablage“ (zweites Laufwerk einbinden, Modelle verschieben und löschen, Befehle).

## 2.33.0 (2026-12-24)
- Hostkarte: Modelle und Speicher (löschen, Modellablage auf anderem Laufwerk)

## 2.32.1 (2026-12-24)
- Hostkarte: Festplatten-Balken heißt HDD statt Platte

## 2.32.0 (2026-12-24)
- Router: Sampling je Modell (Temperatur, top_p, top_k, min_p, Strafen)

## 2.31.0 (2026-12-23)
- Änderungsprotokoll und Prüfhaken (Datenschutz/Guardrails)

## 2.30.2 (2026-12-23)
- Hostkarte: Belegung der Festplatten mit Balken

## 2.30.1 (2026-12-23)
- NemoChonk Nano 95B im Katalog (Q4, IQ2); MTP-Dateien beim Download überspringen

## 2.30.0 (2026-12-23)
- llama.cpp auf d7d2761 (23.12.2026, RPC-Protokoll 12) in Node und App
- Muse Glimmer 1.5 im Katalog (Q4/Q8), KV-Schätzung für Sliding Window und Kopfzahl je Schicht, rpc12

## 2.29.0 (2026-12-22)
- Spracherkennung (Whisper) als Host-Dienst mit Modellauswahl, /v1/audio/transcriptions

## 2.28.1 (2026-12-21)
- Monitor: Zeit bis zum ersten Token je Anfrage

## 2.28.0 (2026-12-21)
- Monitor: Filter für die letzten Anfragen und CSV-Export

## 2.27.0 (2026-12-21)
- Monitor und Statistik: Kontext-Füllstand und erkannte Komprimierung

## 2.26.9 (2026-12-21)
- Strata: Neueinrichten behält die Karten und Rollen der Konfiguration

## 2.26.8 (2026-12-20)
- Strata: Neueinrichten findet die Familie aller Modelltabellen (Qwen4 u. a.)

## 2.26.7 (2026-12-20)
- Maya: DeepSeek-V4.1-Flash-1214 and Maya's newer models in "Weiteres Modell"

## 2.26.6 (2026-12-18)
- Planner: a context above the model's training context is capped before the split, so the KV cache no longer pushes layers off the GPU (MyrmidLM 2.26.3)
- Monitor: "Jetzt in Arbeit" lists the requests running now (who, model, host, since when, waiting or writing) (MyrmidLM 2.26.4)
- Monitor: running requests can be cancelled from "Jetzt in Arbeit" (MyrmidLM 2.26.5)
- Strata: "Weiteres Modell" reads every family table of Strata's setup (Qwen4)

## 2.26.2 (2026-12-17)
- Router: a model server that can't be reached hands the request to another model of the same role or group instead of answering 502
- Hosts: a PC that takes the connection but answers /status slowly stays awake instead of showing "schläft"

## 2.26.1 (2026-12-14)
- Rig live: PCIe lanes per card (x16, x8, x4) beside the card's name

## 2.26.0 (2026-12-14)
- Updates: switch the PCs one after the other, or each by hand

## 2.25.0 (2026-12-11)
- Strata: Main, Helper, Off per card in the dashboard

## 2.24.2 (2026-12-11)
- Own API keys see the models, not the cluster behind them

## 2.24.1 (2026-12-11)
- Statistik: "Herkunft" by PC and program instead of the program alone

## 2.24.0 (2026-12-11)
- Master keeps lasting usage statistics; new "Statistik" tab

## 2.23.2 (2026-12-10)
- Help: how to attach a host or worker to the master

## 2.23.1 (2026-12-05)
- Strata (and the other engines) start again after a reboot: "info" no longer replaces the start request

## 2.23.0 (2026-12-05)
- NVIDIA: driver kept on branch 580 for older cards; "driver updated, reboot" shown in the host card

## 2.22.9 (2026-12-04)
- Image engine finds a versioned CUDA toolkit and rebuilds for the GPU by itself

## 2.22.8 (2026-12-04)
- Dashboard: embedding and image model state as coloured pills

## 2.22.7 (2026-12-04)
- Host may run programs from its cache directory (image engine: EACCES right after the build)

## 2.22.6 (2026-12-04)
- Image engine: a build cut off while linking counts as not built and is rebuilt

## 2.22.5 (2026-12-04)
- Image model: an exception in the start thread shows as an error, not "startet …" forever

## 2.22.4 (2026-12-04)
- Image model: a start that never answers ends with an error instead of "startet …" forever

## 2.22.3 (2026-12-04)
- ninfer: requests carry the engine's own model name (myrmid, big and group names answered 404 "model not found")

## 2.22.2 (2026-12-04)
- Engine installs, updates and model downloads show their progress in the host card

## 2.22.1 (2026-12-03)
- Wartung und kleine Korrekturen

## 2.21.3 (2026-12-03)
- Image model build: a new start ends the old build entirely; failing steps are named

## 2.22.0 (2026-12-03)
- vLLM as an engine (venv via uv, models from Hugging Face, tensor parallel over the ticked cards)

## 2.21.2 (2026-12-03)
- install.sh: driver loaded but no card visible no longer aborts the install

## 2.21.1 (2026-12-03)
- Dashboard: host card used the power limits before defining them

## 2.21.0 (2026-12-02)
- GPU power limits per host: shown and set in the host card, kept across reboots

## 2.20.0 (2026-12-01)
- ninfer as an engine for the Tesla V100 (built with CUDA 12.9 for sm_70, run-v100.sh, cards via CUDA_VISIBLE_DEVICES)

## 2.19.4 (2026-12-01)
- Host start after a boot: wait until llama.cpp sees every NVIDIA GPU (per-GPU layout kept), never give up restarting

## 2.19.3 (2026-11-28)
- Monitor: expert cache VRAM hit rate per request (Strata, Maya, PolyStrata); their running/waiting requests from JSON metrics

## 2.19.2 (2026-11-28)
- Strata: no --gpu when the cards are the configuration's own, so its Main/Helper roles count

## 2.19.1 (2026-11-26)
- API keys: limits per key (models, tokens per day and month, parallel requests, expiry)

## 2.19.0 (2026-11-26)
- Router: API keys of their own (Zugänge) with use per key, day and model; disable, rotate, delete

## 2.18.4 (2026-11-25)
- Router: /v1/models names each model's context (context_length, max_model_len) for agents like Hermes

## 2.18.3 (2026-11-25)
- Another model: no context/KV fields of its own (the engine's settings set them); PolyStrata's Qwen list fixed

## 2.18.2 (2026-11-25)
- Strata/PolyStrata: families whose sizes live in the shared MODELS (PolyStrata's GLM 5.3 Flash) in the model list

## 2.18.1 (2026-11-25)
- Host cards: layout and PC buttons stay in view, model and settings fold away

## 2.18.0 (2026-11-25)
- PolyStrata as a fourth engine (Strata's layout and server, its own engine for many more models)

## 2.17.3 (2026-11-25)
- Maya: CUDA 12 for older cards failed at install (strata_cuda12_env took no engine)

## 2.17.2 (2026-11-25)
- Hosts: a default thinking level per model, set by the router for requests that name none

## 2.17.1 (2026-11-25)
- Strata and Maya: set up another model from the dashboard (family and build from the engine's own setup)

## 2.17.0 (2026-11-25)
- Project Maya as a third engine beside llama.cpp and Strata

## 2.16.8 (2026-11-25)
- Hosts: parallel requests per model (llama.cpp slots, Strata batch slots), running and waiting shown

## 2.16.7 (2026-11-25)
- Monitor: the asking machine's name or address under the client

## 2.16.6 (2026-11-25)
- Rig live: GPUs kept for images or embeddings show their model and image jobs

## 2.16.5 (2026-11-25)
- Monitor: average speed of the last hour, RAM per host

## 2.16.4 (2026-11-25)
- Strata: CUDA 12 engine for older cards set up by itself

## 2.16.3 (2026-11-24)
- Strata: older cards (Pascal, Volta) get the CUDA 12 engine from the dashboard

## 2.16.2 (2026-11-24)
- Strata: a failed start quotes the exception, not 'Traceback (most recent call last):'

## 2.16.1 (2026-11-24)
- Bilder: VRAM-Budget und Sparmodus für kleine GPUs, Ursache bei CUDA-Fehlern auf der Host-Karte, sd-server-Log; reservierte GPU auch unter Vulkan gesperrt

## 2.16.0 (2026-11-24)
- Bilder: Engine ComfyUI (Installation, /comfy/ mit Key, WebSocket), moderne Modelle (Z-Image Turbo, FLUX.1 schnell, Qwen-Image), OpenAI-Anfragen auch über ComfyUI

## 2.15.0 (2026-11-24)
- Release-Workflow: ein vorab angelegtes Release wird ergänzt statt abzubrechen
- Bilder: Host baut sd-server (stable-diffusion.cpp), lädt ein Bildmodell (CPU oder reservierte GPU), Router bietet /v1/images/generations an

## 2.14.1 (2026-11-23)
- Rig live: each GPU tile shows its load of the last minutes

## 2.14.0 (2026-11-23)
- Embeddings: Host lädt ein Embedding-Modell (CPU oder reservierte GPU), Router bietet /v1/embeddings an

## 2.13.0 (2026-11-23)
- Hosts: speculative decoding (MTP or a draft model), its hit rate in the monitor

## 2.12.5 (2026-11-22)
- Rig live: a card Strata doesn't use shows as free, and each tile names its card

## 2.12.4 (2026-11-22)
- Host card: install Strata from the dashboard

## 2.12.3 (2026-11-22)
- Container builds ship libnccl, and a GPU module that can't load counts as missing

## 2.12.2 (2026-11-22)
- Dashboard: hosts show online/offline beside what their model does

## 2.12.1 (2026-11-22)
- install.sh: rebuild a CPU-only build once the GPU's backend is there

## 2.12.0 (2026-11-22)
- Dashboard: help tab, and the logo as the browser tab's icon

## 2.11.0 (2026-11-22)
- Dashboard: Rig live, subjects in the router, a dark theme to choose

## 2.10.0 (2026-11-22)
- Ältere NVIDIA-Karten (Volta, Pascal, Maxwell) neben neueren Karten
- install.sh: ohne CUDA-12-Paket für ältere Karten im 12.9-Container bauen
- Router: Open WebUI's background jobs to the fast model, the cooler GPU on a tie, why in the monitor

## 2.9.5 (2026-11-20)
- Strata: while it loads, its process tells that it runs

## 2.9.4 (2026-11-20)
- Strata: a failed start quotes this start's log lines, not an older run's error

## 2.9.3 (2026-11-20)
- Strata settings: a configuration without --kv shows Strata's default int8

## 2.9.2 (2026-11-20)
- Strata: context and KV cache from the dashboard

## 2.9.1 (2026-11-20)
- Dashboard: switching the engine (and opening the GPU groups) redraws the card at once

## 2.9.0 (2026-11-20)
- Host: GPU groups, one model per group of GPUs

## 2.8.5 (2026-11-20)
- Strata on one GPU of several, llama.cpp models on the others

## 2.8.4 (2026-11-20)
- Strata: choose its GPUs in the host card

## 2.8.3 (2026-11-20)
- Strata: when systemctl gives the host no answer, Strata's port tells the state

## 2.8.2 (2026-11-20)
- Strata: the master passes the host's engine and Strata fields to the dashboard

## 2.8.1 (2026-11-18)
- Strata: myrmid strata install, and Strata's new terminal/ folder layout

## 2.8.0 (2026-11-18)
- Host: Strata as an alternative engine to llama.cpp

## 2.7.3 (2026-11-18)
- Build: llama-server without its own web page (its prebuilt assets from Hugging Face broke the build)

## 2.7.2 (2026-11-18)
- Router: a request for big with an image goes to a model that reads images when big can't

## 2.7.1 (2026-11-18)
- Hosts: choose the image part per host (on the GPU when there is room, in RAM, or off)

## 2.7.0 (2026-11-17)
- Dashboard: performance monitor (tiles with history, context fill, cache reuse, request log)

## 2.6.0 (2026-11-17)
- Hosts: save and restore configurations; automatic snapshot before autotune and rollback after two crashes

## 2.5.4 (2026-11-17)
- Installer: no draft model question for a router-only master
- Autotune: try -lm none and CPU share 0 (best in a llama.cpp 1.0 MoE test), only with the model fitting in RAM

## 2.5.3 (2026-11-16)
- Vision: reserve room to encode an image; restart after an OOM one step below the settings that ran

## 2.5.2 (2026-11-16)
- Autotune: a measured expert cache never exceeds what the current plan has room for

## 2.5.1 (2026-11-16)
- Hosts: fix the vision fallback (the log tail is a deque)

## 2.5.0 (2026-11-16)
- Vision: image part in RAM when VRAM is short; fetch a missing image part later; start text-only when it won't load

## 2.4.3 (2026-11-16)
- Hosts: compute buffers on every GPU; after running out of GPU memory while serving, restart smaller

## 2.4.2 (2026-11-16)
- Planner: KV cache only for the attention layers of hybrid models (Qwen3-Next and kin)

## 2.4.1 (2026-11-16)
- Autotune: CPU variants (threads, NUMA) also when some layers stay in RAM

## 2.4.0 (2026-11-16)
- Hosts: remove a PC in the dashboard (and take it in again); optional full CPU clock on workers and hosts

## 2.3.1 (2026-11-16)
- Autotune: try --numa distribute on PCs with several NUMA nodes

## 2.3.0 (2026-11-16)
- Hosts: plan the compute buffer, fall back to a smaller batch and context when a start runs out of GPU memory

## 2.2.1 (2026-11-16)
- Router: map a reasoning_effort the model's template rejects to the nearest one it takes

## 2.2.0 (2026-11-16)
- Hosts: maintenance mode takes a PC out of the routing

## 2.1.2 (2026-11-16)
- Hosts: accept a context typed as 65.536, 65 536 or 64k

## 2.1.1 (2026-11-16)
- Router: prefer a ready host with tight context over waking one; fall back when a host does not wake

## 2.1.0 (2026-11-15)
- Installer: menus and summary; Docker for the router-only master and for CUDA builds

## 2.0.10 (2026-11-15)
- Host: retry a start that runs out of GPU memory with a smaller expert cache

## 2.0.9 (2026-11-15)
- Update: the new release installs its own units when switched to

## 2.0.8 (2026-11-15)
- Autotune: retry out-of-memory variants with a smaller expert cache; memlock drop-in on update

## 2.0.7 (2026-11-15)
- Dashboard: RAM bar in host cards

## 2.0.6 (2026-11-15)
- Autotune: notice a crashed variant; no core dumps from llama-server

## 2.0.5 (2026-11-15)
- Autotune: give up on a variant much slower than the plan

## 2.0.4 (2026-11-15)
- Planner: MoE expert cache over several GPUs fits each GPU

## 2.0.3 (2026-11-15)
- Say why llama-server didn't start

## 2.0.2 (2026-11-15)
- Host downloads: progress with speed and time left; "searching" before

## 2.0.1 (2026-11-14)
- Autotune runs the MoE expert cache test first

## 2.0.0 (2026-11-14)
- Autotune: MoE load mode (direct I/O, mlock) and CPU shares 0.5/0.95
- llama.cpp v1.0.0 (RPC protocol 10) for nodes and the app
- README: note on 2.0 (RPC 10)

## 1.10.0 (2026-11-14)
- Vision models: mmproj download and loading, image routing, images in the test chat

## 1.9.3 (2026-11-14)
- Dashboard: fill the VRAM/CPU bars in host cards; sleeping host layout

## 1.9.2 (2026-11-14)
- Test chat: machine names with special characters, "asleep" in German

## 1.9.1 (2026-11-14)
- Hosts: one download per file; "Laden" retries after an error

## 1.9.0 (2026-11-14)
- Dashboard: test chat with compare mode

## 1.8.3 (2026-11-14)
- Autotune: GPU layouts (all GPUs, tensor split); PCIe link in the dashboard

## 1.8.2 (2026-11-14)
- Dashboard: CPU temperature, and live GPU/CPU values in host cards

## 1.8.1 (2026-11-14)
- Installer: make sure nvidia-smi is there
- Installer: check packages by their candidate, not apt-cache show
- Installer: Ubuntu 26.04 (CUDA, universe) and a driver that needs a reboot
- Installer: read apt-cache policy in English
- Dashboard: keep the host model list open while scrolling

## 1.8.0 (2026-11-13)
- Router-only master: no own model, switchable in the dashboard

## 1.7.0 (2026-11-13)
- Autotune, Qwen3.8-Flash-Next, external servers in the router

## 1.6.2 (2026-11-12)
- KV cache quantization (f16, q8_0, q4_0)

## 1.6.1 (2026-11-12)
- Dashboard: set the master's context window

## 1.6.0 (2026-11-12)
- Router: context-aware routing and routing by example sentences

## 1.5.3 (2026-11-11)
- Name the author as Miki84 in the app and the license

## 1.5.2 (2026-11-11)
- Dashboard: no sleeping worker for a PC that became a host; app credits

## 1.5.1 (2026-11-11)
- Release workflow: build the app with Flutter 3.47
- Release workflow: check out the app's submodules
- App: the battery button works on Huawei and Xiaomi too

## 1.5.0 (2026-11-11)
- CI: build without apt, current action versions
- Release workflow: build the APKs by hand too
- MyrmidLM logo

## 1.4.1 (2026-11-11)
- myrmid scan: list hosts as hosts, explain a wrong protocol

## 1.4.0 (2026-11-11)
- Router: "fastest first" switch

## 1.3.1 (2026-11-11)
- Hosts: don't fail on model folders the service may not read

## 1.3.0 (2026-11-11)
- Workers and hosts get the master's key on their own

## 1.2.1 (2026-11-11)
- Dashboard: running version next to the title

## 1.2.0 (2026-11-10)
- Hosts: one model per GPU, switchable in the dashboard

## 1.1.1 (2026-11-10)
- first commit
- add license and readme
- config files
- app code
- android + ios stuff
- fix platform support notes
- trim platform table
- remove security section
- Web build
- feat: Add Stability AI cloud gen, safetensors local storage, and file import
- feat: enhance model loading UI, add tokens/sec tracking, and prepare for local vision support
- working on image models
- feat: initialize cross-platform LLM architecture with native Android integration and foundational services
- jj
- feat: implement model management system with support for local and online model browsing, importing, and inference
- feat: implement core chat infrastructure including UI components, state management controllers, and inference service integration
- feat: implement flutter_litert_lm plugin and integrate chat and model management controllers
- feat: implement complete AI chat client architecture with model management, inference services, and tunnel support
- Image generation model support
- fix conflict
- blank
- code merge
- code handover
- app name changed
- image generation on ios
- image generation models are working
- publishing on playstore
- ios part comp
- ios app
- release
- feat: implement core chat infrastructure including state management, speech-to-text, and Android platform configuration
- feat: add ModelController, model view, and Android inference service for local model management
- feat: implement native platform channels for model management and network tunneling on Android
- images changes
- refactor: remove deprecated legacy authentication module and associated service files
- feat: implement chat controller and native Android FFI infrastructure for local inference
- chore: ignore dirty submodule changes in stable-diffusion
- chore: remove deprecated utility module and associated test files
- feat: implement chat controller and core project architecture with initial image generation and session management support
- feat: implement ModelController to manage AI model downloading, filtering, and classification
- feat: implement image generation service and add Android native GPU backend support libraries
- feat: integrate OpenCL support with headers and JNI libraries for Android target
- feat: integrate sd_flutter_android plugin for accelerated local image generation with backend auto-detection
- feat: implement settings management, app constants, image service, and UI layers for model and configuration handling
- feat: initialize core services, app configuration, and constant definitions for the cross-platform LLM client.
- feat: add AppLogService for diagnostic tracking and InferenceService for cross-platform local LLM execution support
- feat: initialize core project structure with app constants, FFI bindings, and UI views
- Image added
- add imgs
- feat: implement model management infrastructure including model controller and platform-specific inference services
- v3 release
- feat: implement core chat, model, and inference services with native Android integration
- feat: implement core application architecture with main entry point, chat message model, and initial UI widgets
- merging
- feat: Add NPU tab to models and update iOS backend mapping
- fix: Enable NPU tab filtering in ModelController
- feat: Add Apple CoreML NPU models to catalog
- fix: Update CoreML model URLs to valid resolvable files for display
- Revert: Remove misleading Apple NPU placeholder models
- NPU working
- batch image
- ios release
- release: PrivateLM 1.0.5 issue fixes
- chore(ios): update iOS project for SPM plugin integration
- chore: clean up analyzer warnings
- chore: resolve remaining lint hints
- fix(tasks): avoid using disposed TextEditingController during dialog close
- fix(security): lock down local API server and stop leaking API keys
- fix(ui): show disabled switches as faded; explain locked API key toggle
- fix(litert): prevent ANR when resetting a conversation mid-generation
- fix: make stop/cancel actually stop generation; harden local API server
- fix(server): keep 'Allow network access' setting across app restarts
- fix(downloads): resumable pause, no deleting live .part files, TAESD readiness
- fix: hangs and timeouts in image loading, local generation and cloud calls
- docs: mark Task Management as in development (#45)
- feat(gguf): Vulkan GPU offload and per-CPU-generation backends (#41)
- feat: GGUF memory estimate before loading, and stop sequences
- fix(downloads): surface DownloadManager state; fall back when it never starts (#36)
- fix: support 32-bit Android for GGUF; clear errors for unsupported models (#46)
- fix(gguf): reuse the KV cache prefix instead of stacking every turn (#37)
- feat(models): let users remove custom model entries (#40)
- feat(catalog): replace Gemma 2 2B with Gemma 3 1B (#39)
- fix(models): complete downloads flagged as 'Incomplete Model File' (#44)
- feat(llama): GGUF vision via mtmd and llama.cpp b11157
- feat: redesign the app, GGUF vision, new models (v1.0.6)
- feat(updates): in-app updates from GitHub Releases
- refactor(settings): grouped rows with sub-pages
- feat(models): My models / Browse / Cloud, folder import, avatars
- chore: release 1.0.7
- feat(cluster): run GGUF models across phones and iPads
- feat(cluster): serve PCs, re-find workers, stop crashes, more models
- chore: update Gradle wrapper and iOS lockfiles
- Linux PC nodes: GPU workers and PC master/server for the phone cluster
- Linux node: lend worker RAM, AMD via Vulkan, split by each card's memory
- Linux node: plan by time per token, keep the output head local, bench
- Linux node: MoE stays local with experts in RAM, MTP, tune-mtp, bench at real settings
- Linux node: web dashboard on the master, status endpoint on workers
- Linux node: router between a fast and a big model, switchable in the dashboard
- Linux node: Vulkan needs SPIRV-Headers
- Linux node: pick and download models that fit; iGPU shares RAM
- Linux node: shrink the context when the model doesn't fit; no restart loop
- Linux node: rebalance automatically when workers come or go
- Linux node: install over a running service
- Linux node: hosts that load whole models, router spreads requests over them
- Linux node: planner learns from measurements, draft models, Wake-on-LAN
- llama.cpp b12233 (RPC 9) for node and app; MoE expert cache in the planner
- Linux node: parallel build jobs by free memory
- Linux node: no draft for small models; dashboard test feeds calibration
- Linux node: announce the fastest link, follow cable and Wi-Fi changes
- Linux node: dashboard test can no longer hang on 'Test läuft'
- Linux node: switch the master's model and a PC's role from the dashboard
- MyrmidLM: own name and repo, installer from GitHub, cluster-wide updates
- Dashboard: a visible model picker instead of the hidden text field

