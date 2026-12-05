#!/usr/bin/env bash
# MyrmidLM: Installation eines PCs als Master (Server), Worker oder Host.
#
# Von überall mit Internet:
#
#   curl -fsSL https://raw.githubusercontent.com/Miki84/MyrmidLM/main/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/Miki84/MyrmidLM/main/install.sh | bash -s -- --role worker
#
# Oder aus einem geklonten Repo: ./install.sh. Als normaler Benutzer mit
# sudo-Rechten starten. Ein PC mit der alten Installation (privatelm-node)
# wird übernommen: Schlüssel, Messwerte, Modelle und Einstellungen bleiben.
#
# Optionen (alle optional, sonst wird gefragt):
#   --role master|worker|host  Rolle dieses PCs
#   --model DATEI|auto|none  Master: GGUF-Modell (auto: passendes wählen/laden;
#                            none: nur Router, z. B. als VM ohne GPU, Modelle auf Hosts)
#   --workers MODUS          Master: auto (Standard) | all | off | IP:Port,IP:Port
#   --master-ip IP[,IP]      Worker/Host: Ports nur für den Master öffnen (alle seine Adressen)
#   --cluster-key KEY        Worker/Host: API-Key des Masters (dort: myrmid key)
#   --draft auto|off|DATEI   Master: Entwurfsmodell für mehr Tempo (Standard: fragen)
#   --host-sleep MIN         Master: Hosts nach MIN Minuten ohne Anfrage schlafen legen
#   --port N                 Master: API-Port (Standard 8080)
#   --fast-model DATEI|auto  Master: kleines Zweitmodell für einfache Anfragen (Router)
#   --backends LISTE         z. B. cuda,vulkan (Standard: automatisch)
#   --version X.Y.Z          diese Version statt der neuesten
#   --channel stable|main    Updates aus Releases (Standard) oder jedem Stand von main
#   --no-auto-update         neue Versionen bauen, aber nur auf Klick im Dashboard umstellen
#   --repo URL               anderes Repo (Fork, Spiegel)
#   --src DIR                lokalen Klon als Quelle nehmen (ohne Download)
#   --docker                 Master nur als Router: im Docker-Container laufen lassen;
#                            PC mit NVIDIA-GPU: llama.cpp im CUDA-Container bauen
#                            (kein CUDA-Toolkit auf dem System)
#   --native                 ohne Docker (alles direkt auf dem System)
#   --plain                  Fragen als Text statt Auswahlmenü
#   --no-service             keinen systemd-Dienst einrichten
#   --yes                    Standardantworten ohne Rückfrage
#   --dry-run                nur anzeigen, was passieren würde
#
# Ohne Optionen fragt das Skript alles in Auswahlmenüs ab und zeigt vor dem
# Start eine Zusammenfassung. Es kann gefahrlos erneut gestartet werden (z. B.
# nach einem Neustart für den NVIDIA-Treiber): Erledigte Schritte werden
# übersprungen.
set -euo pipefail

REPO_URL="https://github.com/Miki84/MyrmidLM.git"
PREFIX="/opt/myrmid"
SRC_DIR="$PREFIX/src"
CONF=/etc/myrmid/myrmid.conf
OLD_PREFIX="/opt/privatelm-node"  # before the rename

ROUTER_ONLY=0 ROLE="" MODEL="" WORKERS="" PORT="8080" BACKENDS="" MASTER_IP="" FAST_MODEL="-" CLUSTER_KEY=""
DRAFT="" HOST_SLEEP="" WANT_VERSION="" CHANNEL="" AUTO_UPDATE="on" LOCAL_SRC=""
SERVICE=1 YES=0 DRY=0 DOCKER="" PLAIN=0
RUN_DOCKER=0 BUILD_MODE=native

ORIG_ARGS=("$@")  # to show the exact command for the rerun after a reboot
while [[ $# -gt 0 ]]; do
    case "$1" in
        --role) ROLE="$2"; shift 2 ;;
        --version) WANT_VERSION="${2#v}"; shift 2 ;;
        --channel) CHANNEL="$2"; shift 2 ;;
        --no-auto-update) AUTO_UPDATE="off"; shift ;;
        --repo) REPO_URL="$2"; shift 2 ;;
        --src) LOCAL_SRC="$(cd "$2" && pwd)"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --workers) WORKERS="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --master-ip) MASTER_IP="$2"; shift 2 ;;
        --cluster-key) CLUSTER_KEY="$2"; shift 2 ;;
        --draft) DRAFT="$2"; shift 2 ;;
        --host-sleep) HOST_SLEEP="$2"; shift 2 ;;
        --fast-model) FAST_MODEL="$2"; shift 2 ;;
        --backends) BACKENDS="$2"; shift 2 ;;
        --docker) DOCKER=docker; shift ;;
        --native) DOCKER=native; shift ;;
        --plain) PLAIN=1; shift ;;
        --no-service) SERVICE=0; shift ;;
        --yes|-y) YES=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,42p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unbekannte Option: $1 (--help zeigt alle)" >&2; exit 2 ;;
    esac
done

# ── Hilfsfunktionen ──────────────────────────────────────────────────────────

if [[ -t 1 ]]; then B=$'\e[1m' G=$'\e[32m' Y=$'\e[33m' R=$'\e[31m' N=$'\e[0m'; else B="" G="" Y="" R="" N=""; fi
step() { echo; echo "${B}==> $*${N}"; }
info() { echo "    $*"; }
ok()   { echo "    ${G}✓${N} $*"; }
warn() { echo "    ${Y}!${N} $*" >&2; }
die()  { echo; echo "${R}Fehler:${N} $*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

SUDO=""
[[ $EUID -ne 0 ]] && SUDO="sudo"

# Rückfragen über das Terminal, auch wenn das Skript per Pipe kommt.
TTY_OK=0
if [[ $YES -eq 0 ]] && { : </dev/tty; } 2>/dev/null; then TTY_OK=1; fi

# Führt einen Befehl aus (bei --dry-run nur anzeigen).
run() {
    echo "    ${B}\$${N} $*"
    [[ $DRY -eq 1 ]] && return 0
    "$@"
}
srun() { run $SUDO "$@"; }

# Auswahlmenüs mit Pfeiltasten (whiptail, bei Debian und Ubuntu dabei), sonst
# Fragen als Text. --plain oder ein einfaches Terminal: immer Text.
USE_WT=0
if [[ $TTY_OK -eq 1 && $PLAIN -eq 0 && "${TERM:-dumb}" != dumb ]] && have whiptail; then USE_WT=1; fi
WT_TITLE="MyrmidLM – Installation"
wt() { whiptail --backtitle "$WT_TITLE" "$@" 3>&1 1>/dev/tty 2>&3 </dev/tty; }

# ask "Frage" "Standard" -> Antwort auf stdout
ask() {
    local q="$1" def="${2:-}" a
    if [[ $TTY_OK -eq 0 ]]; then echo "$def"; return; fi
    if [[ $USE_WT -eq 1 ]]; then
        a="$(wt --title "Eingabe" --inputbox "$q" 10 78 "$def")" || a="$def"
        echo "$a"
        return
    fi
    read -r -p "    $q${def:+ [$def]}: " a </dev/tty
    echo "${a:-$def}"
}

# ask_yn "Frage" j|n -> Rückgabewert 0 = ja
ask_yn() {
    local q="$1" def="${2:-j}" a hint="[J/n]"
    [[ $def == n ]] && hint="[j/N]"
    if [[ $TTY_OK -eq 1 && $USE_WT -eq 1 ]]; then
        local extra=()
        [[ $def == n ]] && extra=(--defaultno)
        whiptail --backtitle "$WT_TITLE" --title "Frage" --yes-button "Ja" --no-button "Nein" "${extra[@]}" \
            --yesno "$q" 10 78 </dev/tty >/dev/tty 2>&1
        return
    fi
    if [[ $TTY_OK -eq 0 ]]; then a="$def"; else read -r -p "    $q $hint " a </dev/tty; fi
    a="${a:-$def}"
    [[ ${a,,} == j* || ${a,,} == y* ]]
}

# menu TITEL TEXT STANDARD TAG BESCHREIBUNG [TAG BESCHREIBUNG ...] -> setzt MENU
# (kein $(...): ein Abbruch soll das Skript beenden, nicht nur die Subshell)
MENU=""
menu() {
    local title="$1" text="$2" def="$3" a i n dnum=1
    shift 3
    local -a tags=() descs=() items=()
    while [[ $# -gt 1 ]]; do tags+=("$1"); descs+=("$2"); shift 2; done
    n=${#tags[@]}
    MENU="$def"
    [[ $TTY_OK -eq 0 ]] && return 0
    if [[ $USE_WT -eq 1 ]]; then
        for ((i = 0; i < n; i++)); do items+=("${tags[i]}" "${descs[i]}"); done
        local lines rows
        lines=$(printf '%s\n' "$text" | wc -l)
        rows=$(( n < 12 ? n : 12 ))
        MENU="$(wt --title "$title" --notags --ok-button "Weiter" --cancel-button "Abbrechen" \
            --default-item "$def" --menu "$text" $((rows + lines + 8)) 78 "$rows" "${items[@]}")" \
            || die "Abgebrochen."
        return 0
    fi
    for ((i = 0; i < n; i++)); do [[ "${tags[i]}" == "$def" ]] && dnum=$((i + 1)); done
    echo
    echo "    ${B}$title${N}"
    [[ -n "$text" ]] && printf '%s\n' "$text" | sed 's/^/    /'
    for ((i = 0; i < n; i++)); do echo "      $((i + 1))) ${descs[i]}"; done
    while true; do
        read -r -p "    Auswahl [$dnum]: " a </dev/tty
        a="${a:-$dnum}"
        if [[ "$a" =~ ^[0-9]+$ ]] && (( a >= 1 && a <= n )); then MENU="${tags[a - 1]}"; return 0; fi
        for ((i = 0; i < n; i++)); do [[ "${tags[i]}" == "$a" ]] && { MENU="$a"; return 0; }; done
        echo "    Bitte 1 bis $n wählen."
    done
}

# confirm TITEL TEXT JA-KNOPF NEIN-KNOPF -> Rückgabewert 0 = ja (ohne Terminal: ja)
confirm() {
    local title="$1" text="$2" yes="$3" no="$4"
    [[ $TTY_OK -eq 0 ]] && return 0
    if [[ $USE_WT -eq 1 ]]; then
        whiptail --backtitle "$WT_TITLE" --title "$title" --yes-button "$yes" --no-button "$no" \
            --yesno "$text" $(( $(printf '%s\n' "$text" | wc -l) + 8 )) 78 </dev/tty >/dev/tty 2>&1
        return
    fi
    echo
    echo "    ${B}$title${N}"
    printf '%s\n' "$text" | sed 's/^/    /'
    ask_yn "$yes?" j
}

# ── 1. Rolle ─────────────────────────────────────────────────────────────────

echo "${B}MyrmidLM – Installation${N}"
echo "Repo: $REPO_URL · Installationsziel: $PREFIX"

# ── Alte Installation (PrivateLM-Node) ───────────────────────────────────────
# Its settings become the defaults: same role, same model and options.
OLD_ROLE="" OLD_ARGS=""
old_unit_args() {  # old_unit_args NAME -> ExecStart arguments without the program
    local f="/etc/systemd/system/$1.service"
    [[ -f "$f" ]] || return 1
    sed -n 's|^ExecStart=[^ ]*privatelm-node ||p' "$f" | head -1
}
if [[ -d "$OLD_PREFIX" ]] || ls /etc/systemd/system/privatelm-*.service >/dev/null 2>&1; then
    for r in server worker host; do
        if systemctl is-enabled --quiet "privatelm-$r" 2>/dev/null; then
            OLD_ROLE="$r"; OLD_ARGS="$(old_unit_args "privatelm-$r" || true)"; break
        fi
    done
    [[ "$OLD_ROLE" == server ]] && OLD_ROLE=master
    [[ -z "$ROLE" && -n "$OLD_ROLE" ]] && ROLE="$OLD_ROLE"
    if [[ -z "$CLUSTER_KEY" ]] && $SUDO test -s /etc/privatelm-node/cluster_key 2>/dev/null; then
        CLUSTER_KEY="$($SUDO cat /etc/privatelm-node/cluster_key)"
    fi
fi

[[ -z "$ROLE" || "$ROLE" == master || "$ROLE" == worker || "$ROLE" == host ]] || die "--role muss master, worker oder host sein."

# ── 2. System erkennen ───────────────────────────────────────────────────────

step "System erkennen"
[[ -r /etc/os-release ]] || die "/etc/os-release fehlt, Distribution unbekannt."
# shellcheck disable=SC1091
. /etc/os-release
DISTRO="${ID:-unknown}" DISTRO_VER="${VERSION_ID:-}"
if have apt-get; then PM=apt
elif have dnf; then PM=dnf
elif have pacman; then PM=pacman
else die "Kein unterstützter Paketmanager (apt, dnf oder pacman) gefunden."; fi
ok "${PRETTY_NAME:-$DISTRO} (Paketmanager: $PM)"

gpu_vendors() {
    # PCI display devices (VGA 0x0300, 3D 0x0302 as in Optimus laptops,
    # display 0x0380): found even when no driver is loaded for them.
    local d
    for d in /sys/bus/pci/devices/*; do
        [[ -r "$d/class" && -r "$d/vendor" ]] || continue
        case "$(cat "$d/class")" in 0x0300*|0x0302*|0x0380*) ;; *) continue ;; esac
        case "$(cat "$d/vendor")" in
            0x10de) echo nvidia ;;
            0x1002) echo amd ;;
            0x8086) echo intel ;;
        esac
    done | sort -u | paste -sd' ' -
}
VENDORS="$(gpu_vendors || true)"
if [[ -n "$VENDORS" ]]; then ok "GPUs: $VENDORS"; else warn "Keine GPU gefunden, es wird nur die CPU genutzt."; fi
has_vendor() { [[ " $VENDORS " == *" $1 "* ]]; }

# ── Wie installieren? (alles vorab, mit Zusammenfassung) ─────────────────────

CLI_ROLE="$ROLE" CLI_MODEL="$MODEL" CLI_DOCKER="$DOCKER"
nvcc_found=0
for d in /usr/local/cuda/bin $(ls -d /usr/local/cuda-*/bin 2>/dev/null) /opt/cuda/bin /usr/lib/cuda/bin; do
    [[ -x "$d/nvcc" ]] && nvcc_found=1
done
have nvcc && nvcc_found=1
while true; do
    ROLE="$CLI_ROLE" MODEL="$CLI_MODEL" DOCKER="$CLI_DOCKER" RUN_DOCKER=0 BUILD_MODE=native asked=0
    if [[ -z "$ROLE" ]]; then
        menu "Rolle" "Welche Rolle hat dieser PC?" worker \
            master "Master: API, Dashboard und Router (mit eigenem Modell oder nur Router)" \
            worker "Worker: leiht GPU und RAM für ein auf mehrere PCs verteiltes Modell" \
            host "Host: lädt ein ganzes Modell auf die eigene GPU"
        ROLE="$MENU" asked=1
    fi
    if [[ "$ROLE" == master && -z "$MODEL" && ! ( "$OLD_ROLE" == master && -n "$OLD_ARGS" ) ]]; then
        menu "Master" "Soll der Master selbst ein Modell laden?" "$( [[ -n "$VENDORS" ]] && echo model || echo router )" \
            model "Ja: eigenes Modell auf diesem PC (Auswahl nach dem Bauen)" \
            router "Nein: nur Router (z. B. VM ohne GPU), die Modelle laufen auf Hosts"
        [[ "$MENU" == router ]] && MODEL=none
        asked=1
    fi
    if [[ "$ROLE" == master && "$MODEL" == none ]]; then
        if [[ -z "$DOCKER" ]]; then
            menu "Installationsart" "Wie soll der Master laufen?" native \
                native "Nativ als systemd-Dienst (für einen eigenen PC oder eine VM)" \
                docker "Im Docker-Container (praktisch für NAS, Proxmox, Portainer)"
            DOCKER="$MENU" asked=1
        fi
        [[ "$DOCKER" == docker ]] && RUN_DOCKER=1
    elif [[ "$VENDORS" == nvidia && $nvcc_found -eq 0 ]]; then
        if [[ -z "$DOCKER" ]]; then
            menu "llama.cpp bauen" "Diese NVIDIA-GPU braucht llama.cpp mit CUDA. Wo soll es gebaut werden?" docker \
                docker "Im Docker-Container (empfohlen, kein CUDA-Toolkit nötig, ca. 5 GB)" \
                native "Direkt auf dem System: installiert das CUDA-Toolkit (ca. 4 GB)"
            DOCKER="$MENU" asked=1
        fi
        [[ "$DOCKER" == docker ]] && BUILD_MODE=docker
    elif [[ "$DOCKER" == docker ]]; then
        info "Bauen im Container gibt es nur für PCs mit NVIDIA-GPU ohne CUDA-Toolkit; es wird direkt gebaut."
    fi

    case "$ROLE:$MODEL" in
        master:none) r="Master, nur Router" ;;
        master:*) r="Master mit eigenem Modell" ;;
        worker:*) r="Worker" ;;
        host:*) r="Host" ;;
    esac
    if [[ $RUN_DOCKER -eq 1 ]]; then how="Docker-Container (ghcr.io/miki84/myrmidlm, sonst hier gebaut)"
    else how="systemd-Dienst (myrmid-$( [[ "$ROLE" == master ]] && echo server || echo "$ROLE"))"; fi
    if [[ $RUN_DOCKER -eq 1 ]]; then build="im Image enthalten (CPU)"
    elif [[ "$BUILD_MODE" == docker ]]; then build="im CUDA-Container gebaut (kein CUDA-Toolkit auf dem System)"
    else build="direkt auf dem System gebaut (CUDA-Toolkit/Vulkan nach Bedarf, mit Rückfrage)"; fi
    case "$ROLE:$MODEL" in
        master:none) next="API-Port, Schlafzeit der Hosts" ;;
        master:*) next="Modell (Liste nach dem Bauen), Worker, Port, Zweitmodell" ;;
        *) next="Master-IP (Firewall), RAM verleihen" ;;
    esac
    summary="Rolle:      $r
Läuft als:  $how
llama.cpp:  $build
GPUs:       ${VENDORS:-keine}
Version:    ${WANT_VERSION:-neueste}$( [[ "$CHANNEL" == main ]] && echo " (main)")
Updates:    $( [[ $AUTO_UPDATE == on ]] && echo "automatisch" || echo "auf Klick im Dashboard")
Ziel:       $PREFIX
Danach:     $next"
    if confirm "Zusammenfassung" "$summary" "Installieren" "Ändern"; then break; fi
    [[ $asked -eq 1 ]] || die "Abgebrochen (alles war per Option festgelegt; nichts verändert)."
done
ok "Rolle: $ROLE$( [[ $RUN_DOCKER -eq 1 ]] && echo ", im Docker-Container")$( [[ "$BUILD_MODE" == docker ]] && echo ", Bauen im CUDA-Container")"

# apt_has PACKAGE: installable here? (apt-cache show also succeeds for a name
# that other packages only refer to, e.g. nvidia-vulkan-icd on Ubuntu)
apt_has() {
    # LC_ALL=C: a German system says "Installationskandidat:" instead of "Candidate:"
    [[ "$(LC_ALL=C apt-cache policy "$1" 2>/dev/null | awk '/Candidate:/ {print $2; exit}')" =~ ^[0-9] ]]
}

pkg_install() {
    case "$PM" in
        apt) srun apt-get install -y "$@" ;;
        dnf) srun dnf install -y "$@" ;;
        pacman) srun pacman -S --needed --noconfirm "$@" ;;
    esac
}

# ── 3. Grundpakete ───────────────────────────────────────────────────────────

step "Grundpakete installieren"
if [[ $RUN_DOCKER -eq 1 ]]; then  # alles Weitere steckt im Image
    case "$PM" in
        apt) srun apt-get update; pkg_install git python3 qrencode curl ca-certificates iproute2 ;;
        dnf) pkg_install git python3 qrencode curl iproute ;;
        pacman) pkg_install git python qrencode curl iproute2 ;;
    esac
else
case "$PM" in
    apt)
        srun apt-get update
        # Ubuntu server images may come without universe (glslc, zeroconf) and multiverse (CUDA)
        if [[ "$DISTRO" == ubuntu ]] && ! apt_has glslc; then
            info "Aktiviere die Ubuntu-Paketquellen universe und multiverse ..."
            pkg_install software-properties-common
            srun add-apt-repository -y universe
            srun add-apt-repository -y multiverse
            srun apt-get update
        fi
        pkg_install build-essential cmake git python3 python3-venv python3-zeroconf qrencode pciutils curl ca-certificates ethtool ;;
    dnf)
        pkg_install gcc-c++ make cmake git python3 python3-zeroconf qrencode pciutils curl ethtool ;;
    pacman)
        pkg_install base-devel cmake git python python-zeroconf qrencode pciutils curl ethtool ;;
esac
fi

# Docker: aus den Paketen der Distribution.
install_docker() {
    if have docker && $SUDO docker info >/dev/null 2>&1; then return 0; fi
    if ! have docker; then
        ask_yn "Docker ist nicht installiert. Jetzt installieren?" j || die "Ohne Docker: Skript mit --native erneut starten."
        case "$PM" in
            apt) pkg_install docker.io ;;
            dnf) pkg_install moby-engine || pkg_install docker ;;
            pacman) pkg_install docker ;;
        esac
    fi
    srun systemctl enable --now docker
    [[ $DRY -eq 1 ]] || $SUDO docker info >/dev/null 2>&1 || die "Docker läuft nicht (systemctl status docker)."
    ok "Docker: $($SUDO docker --version 2>/dev/null || echo bereit)"
}

# ── NVIDIA: Generation, Treiber, CUDA ────────────────────────────────────────

# Oldest NVIDIA generation in this PC, from the chip names lspci shows
# (GM108M = Maxwell). It decides the driver branch and the CUDA version.
nvidia_generation() {
    local chips c gen=modern
    chips="$(lspci -d 10de: 2>/dev/null | grep -E 'VGA|3D|Display' | grep -oE '\b(GF|GK|GM|GP|GV)[0-9]+' || true)"
    for c in $chips; do
        case "$c" in
            GF*) gen=fermi ;;
            GK*) [[ $gen != fermi ]] && gen=kepler ;;
            GM*) [[ $gen == modern || $gen == volta || $gen == pascal ]] && gen=maxwell ;;
            GP*) [[ $gen == modern || $gen == volta ]] && gen=pascal ;;
            GV*) [[ $gen == modern ]] && gen=volta ;;
        esac
    done
    echo "$gen"
}

# Debian: the NVIDIA driver is in contrib/non-free. Adds them to every
# Debian source (sources.list and the newer .sources files), with a backup.
debian_enable_nonfree() {
    local f changed=0
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list; do
        [[ -f "$f" ]] || continue
        if grep -qE '^deb .*debian.* main' "$f" && ! grep -qE '^deb .*debian.* main.*non-free( |$)' "$f"; then
            srun cp "$f" "$f.privatelm-bak"
            srun sed -i -E '/^deb(-src)? .*debian.* main/ { / contrib( |$)/! s/$/ contrib/; / non-free( |$)/! s/$/ non-free/; / non-free-firmware( |$)/! s/$/ non-free-firmware/ }' "$f"
            changed=1
        fi
    done
    for f in /etc/apt/sources.list.d/*.sources; do
        [[ -f "$f" ]] || continue
        grep -qiE '^URIs:.*debian' "$f" || continue  # only Debian's own sources, not third-party ones
        if grep -qE '^Components:.*main' "$f" && ! grep -qE '^Components:.*non-free( |$)' "$f"; then
            srun cp "$f" "$f.privatelm-bak"
            srun sed -i -E '/^Components:/ { / contrib( |$)/! s/$/ contrib/; / non-free( |$)/! s/$/ non-free/; / non-free-firmware( |$)/! s/$/ non-free-firmware/ }' "$f"
            changed=1
        fi
    done
    if [[ $changed -eq 1 ]]; then
        ok "Paketquellen um contrib/non-free ergänzt (Sicherung: *.privatelm-bak)."
    fi
    srun apt-get update
}

fedora_enable_rpmfusion() {
    rpm -q rpmfusion-nonfree-release >/dev/null 2>&1 && return 0
    local v
    v="$(rpm -E %fedora)"
    pkg_install "https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$v.noarch.rpm" \
                "https://mirrors.rpmfusion.org/nonfree/fedora/rpmfusion-nonfree-release-$v.noarch.rpm"
    ok "RPM Fusion eingerichtet."
}

# The driver runs, but its tool nvidia-smi is missing (Debian installs it only
# as a recommendation, minimal setups skip those): install just the tool.
install_nvidia_smi() {
    local ver=""
    [[ -r /proc/driver/nvidia/version ]] && ver="$(grep -o 'Kernel Module[^0-9]*[0-9]*' /proc/driver/nvidia/version | grep -o '[0-9]*$' || true)"
    case "$DISTRO" in
        ubuntu|pop|linuxmint|elementary|zorin)
            if [[ -n "$ver" ]] && apt_has "nvidia-utils-$ver-server" && dpkg -l | grep -q "nvidia-.*-$ver-server"; then
                pkg_install "nvidia-utils-$ver-server"
            elif [[ -n "$ver" ]]; then
                pkg_install "nvidia-utils-$ver"
            else
                return 1
            fi ;;
        debian) pkg_install nvidia-smi ;;
        fedora) pkg_install xorg-x11-drv-nvidia-cuda ;;
        arch|endeavouros|manjaro|cachyos) pkg_install nvidia-utils ;;
        *) return 1 ;;
    esac
}

# Keeps apt on driver branch 580 (newer ones drop these cards; updates within 580 still come).
# Same text as NVIDIA_PIN_TEXT in myrmid, which keeps it up to date on every update.
nvidia_pin_580() {
    [[ -d /etc/apt/preferences.d ]] || return 0
    local f=/etc/apt/preferences.d/myrmid-nvidia-580
    srun tee "$f" >/dev/null <<'PIN'
# MyrmidLM: this PC has an NVIDIA card older than Turing (Maxwell, Pascal, Volta). Their last driver
# branch is 580: newer branches (590 and up) are kept out, updates within 580 still come.
# Remove this file only when no such card is left in the PC.
Package: /^(nvidia|libnvidia|xserver-xorg-video-nvidia|linux-(modules|objects|signatures)-nvidia)-([a-z0-9]+-)*(59[0-9]|[6-9][0-9][0-9])(-.*)?$/
Pin: release *
Pin-Priority: -1
PIN
    ok "Treiber bleibt auf Zweig 580 (apt nimmt keinen neueren, der diese Karte nicht mehr kennt)"
}
nv_old_gen() { [[ "$1" == maxwell || "$1" == pascal || "$1" == volta ]]; }

# Version of the running driver (595.99.02), from nvidia-smi or the kernel module.
nvidia_driver_version() {
    local v=""
    have nvidia-smi && v="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
    # without a usable card nvidia-smi prints "No devices were found" instead
    [[ "$v" =~ ^[0-9]{3,}\. ]] || v=""
    [[ -z "$v" && -r /proc/driver/nvidia/version ]] && \
        v="$(head -1 /proc/driver/nvidia/version | grep -oE '[0-9]{3,}\.[0-9]+(\.[0-9]+)?' | head -1 || true)"
    echo "$v"
}

# The open kernel module (the default since 560) supports Turing and newer only.
nvidia_open_module() { [[ -r /proc/driver/nvidia/version ]] && grep -q "Open Kernel Module" /proc/driver/nvidia/version; }

# Maxwell, Pascal and Volta: the last driver branch is 580, with the
# proprietary module. Switches an installed newer or open driver to it.
nvidia_switch_to_580() {
    local cur c pkg rm=()
    case "$DISTRO" in
        ubuntu|pop|linuxmint|elementary|zorin)
            cur="$(dpkg-query -W -f='${db:Status-Status} ${Package}\n' 'nvidia-driver-*' nvidia-open 'nvidia-open-*' cuda-drivers 'cuda-drivers-*' 2>/dev/null \
                | awk '$1 == "installed" {print $2}' || true)"
            pkg=nvidia-driver-580
            [[ "$cur" == *-server* ]] && apt_has nvidia-driver-580-server && pkg=nvidia-driver-580-server
            apt_has "$pkg" || { warn "Paket $pkg gibt es in den Paketquellen nicht."; return 1; }
            for c in $cur; do
                [[ "$c" == "$pkg" ]] && continue
                [[ "$c" =~ ^nvidia-driver-[0-9]+(-open|-server|-server-open)?$|^nvidia-open|^cuda-drivers ]] && rm+=("$c-")
            done
            # one apt transaction: the new driver in, the old one out ("paket-")
            pkg_install "linux-headers-$(uname -r)" "$pkg" "${rm[@]}" ;;
        fedora)
            dnf info akmod-nvidia-580xx >/dev/null 2>&1 || { warn "akmod-nvidia-580xx gibt es in RPM Fusion nicht."; return 1; }
            srun dnf install -y --allowerasing akmod-nvidia-580xx xorg-x11-drv-nvidia-580xx-cuda
            info "Kernel-Modul wird gebaut (einige Minuten)..."
            srun akmods --force || true ;;
        *) return 1 ;;
    esac
}

restart_and_rerun() {  # tells how to continue after the reboot, offers it, exits
    echo
    echo "    ${B}$1 Nach dem Neustart das Skript erneut starten:${N}"
    if [[ -f "${BASH_SOURCE[0]:-}" ]]; then echo "    bash $(realpath "${BASH_SOURCE[0]}") ${ORIG_ARGS[*]}"
    else echo "    curl -fsSL https://raw.githubusercontent.com/Miki84/MyrmidLM/main/install.sh | bash -s -- ${ORIG_ARGS[*]}"; fi
    if ask_yn "Jetzt neu starten?" j; then srun systemctl reboot; fi
    exit 0
}

install_nvidia_driver() {  # install_nvidia_driver GENERATION
    local gen="$1" helper=""
    case "$DISTRO" in
        ubuntu|pop|linuxmint|elementary|zorin)
            # Older cards (also next to newer ones): branch 580 with the
            # proprietary module. ubuntu-drivers would pick the newest branch
            # or the open module for the newer card and skip the older one.
            if nv_old_gen "$gen" && apt_has nvidia-driver-580; then
                pkg_install "linux-headers-$(uname -r)" nvidia-driver-580
            else
                # picks the right branch itself
                pkg_install ubuntu-drivers-common
                srun ubuntu-drivers install
            fi ;;
        debian)
            debian_enable_nonfree
            if [[ "$gen" == kepler ]]; then
                apt_has nvidia-tesla-470-driver || \
                    die "Für Kepler-Karten hat ${PRETTY_NAME:-Debian} keinen Treiber mehr (470 gibt es nur bis Debian 12)."
                pkg_install "linux-headers-$(uname -r)" nvidia-tesla-470-driver firmware-misc-nonfree
            else
                # nvidia-smi is only "recommended" there: without it the dashboard has no GPU values
                pkg_install "linux-headers-$(uname -r)" nvidia-driver nvidia-smi firmware-misc-nonfree
                apt_has nvidia-vulkan-icd && pkg_install nvidia-vulkan-icd
            fi ;;
        fedora)
            fedora_enable_rpmfusion
            pkg_install "kernel-devel-$(uname -r)" || pkg_install kernel-devel
            case "$gen" in
                kepler) pkg_install akmod-nvidia-470xx xorg-x11-drv-nvidia-470xx-cuda ;;
                maxwell|pascal|volta)
                    if dnf info akmod-nvidia-580xx >/dev/null 2>&1; then
                        pkg_install akmod-nvidia-580xx xorg-x11-drv-nvidia-580xx-cuda
                    else
                        pkg_install akmod-nvidia xorg-x11-drv-nvidia-cuda
                    fi ;;
                *) pkg_install akmod-nvidia xorg-x11-drv-nvidia-cuda ;;
            esac
            info "Kernel-Modul wird gebaut (einige Minuten)..."
            srun akmods --force || true ;;
        arch|endeavouros|manjaro|cachyos)
            if [[ "$gen" == modern ]]; then
                pkg_install nvidia-open-dkms nvidia-utils linux-headers
            else
                # Arch moved older cards to the AUR (nvidia-580xx / nvidia-470xx).
                local pkg=nvidia-580xx-dkms
                [[ "$gen" == kepler ]] && pkg=nvidia-470xx-dkms
                for h in yay paru; do have "$h" && helper="$h" && break; done
                if [[ -n "$helper" ]]; then
                    run "$helper" -S --needed --noconfirm "$pkg" "${pkg%-dkms}-utils"
                else
                    die "Ältere NVIDIA-Karten brauchen unter Arch $pkg aus dem AUR (z. B. mit yay oder paru).
       Bitte installieren, neu starten und das Skript erneut starten."
                fi
            fi ;;
        *)
            die "Für ${PRETTY_NAME:-$DISTRO} kann das Skript den NVIDIA-Treiber nicht selbst installieren.
       Bitte den Treiber nach der Anleitung der Distribution installieren, neu starten, Skript erneut starten." ;;
    esac
}

# Secure Boot: self-built kernel modules must be signed with a key the
# firmware trusts. Debian and Fedora create one; enroll it here, confirm it
# once in the blue MOK screen at the next boot.
secure_boot_hint() {
    have mokutil || return 0
    mokutil --sb-state 2>/dev/null | grep -qi "enabled" || return 0
    local key=""
    for k in /var/lib/dkms/mok.pub /etc/pki/akmods/certs/public_key.der /var/lib/shim-signed/mok/MOK.der; do
        [[ -f "$k" ]] && key="$k" && break
    done
    echo
    warn "Secure Boot ist an: Das NVIDIA-Modul muss mit einem eigenen Schlüssel signiert sein."
    if [[ -n "$key" ]] && ! mokutil --test-key "$key" 2>/dev/null | grep -q "already enrolled"; then
        info "Gleich wird ein Einmal-Passwort abgefragt. Beim Neustart erscheint ein blauer Bildschirm (MOK):"
        info 'Dort nacheinander: Enroll MOK, Continue, Yes, dieses Passwort, Reboot.'
        srun mokutil --import "$key" || warn "Schlüssel nicht eingetragen; ohne ihn lädt der Treiber nicht."
    else
        info "Ubuntu fragt dabei selbst nach einem Passwort; beim Neustart im blauen MOK-Bildschirm bestätigen."
    fi
}

# CUDA toolkit from NVIDIA's repo (apt, dnf) or the distribution (pacman).
install_cuda() {  # install_cuda PACKAGE DEFAULT_ANSWER
    local pkg="$1" def="$2" repo="" tmp
    case "$DISTRO:$DISTRO_VER" in
        ubuntu:26.04*) repo=ubuntu2604 ;;
        ubuntu:24.04*) repo=ubuntu2404 ;;
        ubuntu:22.04*) repo=ubuntu2204 ;;
        debian:12*) repo=debian12 ;;
        debian:13*) repo=debian13 ;;
        fedora:*) repo="fedora${DISTRO_VER%%.*}" ;;
    esac
    case "${UBUNTU_CODENAME:-}" in  # Mint, Pop!_OS & Co.: the Ubuntu they are built on
        resolute) repo="${repo:-ubuntu2604}" ;;
        noble) repo="${repo:-ubuntu2404}" ;;
        jammy) repo="${repo:-ubuntu2204}" ;;
    esac
    if [[ "$PM" == pacman ]]; then
        [[ "$pkg" == cuda-toolkit ]] || { info "Arch hat nur das aktuelle CUDA, das diese Karte nicht mehr kennt."; return 1; }
        ask_yn "CUDA-Toolkit installieren (ca. 4 GB, schnellste Variante für NVIDIA)?" "$def" || return 1
        pkg_install cuda
        CUDA_BIN=/opt/cuda/bin
        return 0
    fi
    if [[ -z "$repo" ]] || ! curl -fsIL "https://developer.download.nvidia.com/compute/cuda/repos/$repo/x86_64/cuda-keyring_1.1-1_all.deb" >/dev/null 2>&1; then
        # Ubuntu 26.04 and later package CUDA themselves (multiverse)
        if [[ "$PM" == apt && "$DISTRO" == ubuntu && "$pkg" == cuda-toolkit ]] && apt_has cuda-toolkit; then
            ask_yn "CUDA-Toolkit aus den Ubuntu-Paketen installieren (ca. 4 GB, schnellste Variante)?" "$def" || return 1
            pkg_install cuda-toolkit
            find_cuda_bin
            [[ -n "$CUDA_BIN" ]] || { warn "CUDA installiert, aber nvcc nicht gefunden."; return 1; }
            return 0
        fi
        info "Für ${PRETTY_NAME:-$DISTRO} hat NVIDIA kein CUDA-Paketarchiv."
        return 1
    fi
    ask_yn "CUDA-Toolkit${pkg#cuda-toolkit} aus dem NVIDIA-Repo installieren (ca. 4 GB, schnellste Variante)?" "$def" || return 1
    if [[ "$PM" == apt ]]; then
        tmp="$(mktemp -d)"
        run curl -fsSL -o "$tmp/cuda-keyring.deb" \
            "https://developer.download.nvidia.com/compute/cuda/repos/$repo/x86_64/cuda-keyring_1.1-1_all.deb"
        srun dpkg -i "$tmp/cuda-keyring.deb"
        srun apt-get update
        apt_has "$pkg" || { warn "Paket $pkg gibt es für $repo nicht."; return 1; }
    else
        srun dnf config-manager addrepo --from-repofile="https://developer.download.nvidia.com/compute/cuda/repos/$repo/x86_64/cuda-$repo.repo" 2>/dev/null || \
            srun dnf config-manager --add-repo "https://developer.download.nvidia.com/compute/cuda/repos/$repo/x86_64/cuda-$repo.repo"
    fi
    pkg_install "$pkg"
    CUDA_BIN=/usr/local/cuda/bin
    for d in /usr/local/cuda-12.9/bin /usr/local/cuda/bin; do [[ -x "$d/nvcc" ]] && CUDA_BIN="$d" && break; done
    return 0
}

cuda_major() { "$1/nvcc" --version 2>/dev/null | grep -oE 'release [0-9]+' | grep -oE '[0-9]+$' || true; }

# find_cuda_bin [MAX_MAJOR]: sets CUDA_BIN to the newest nvcc found, with
# MAX_MAJOR only up to that CUDA version (12: CUDA 13 dropped Maxwell to Volta).
find_cuda_bin() {
    local d max="${1:-}"
    CUDA_BIN=""
    for d in /usr/local/cuda/bin $(ls -d /usr/local/cuda-*/bin 2>/dev/null | sort -V) /opt/cuda/bin /usr/lib/cuda/bin; do
        cuda_ok "$d" "$max" && CUDA_BIN="$d"
    done
    if [[ -z "$CUDA_BIN" ]] && have nvcc; then
        d="$(dirname "$(command -v nvcc)")"
        cuda_ok "$d" "$max" && CUDA_BIN="$d"
    fi
    return 0
}
cuda_ok() {  # cuda_ok DIR [MAX_MAJOR]
    local m
    [[ -x "$1/nvcc" ]] || return 1
    [[ -z "${2:-}" ]] && return 0
    m="$(cuda_major "$1")"
    [[ -n "$m" ]] && (( m <= $2 ))
}

# ── 4. GPU-Treiber, CUDA, Vulkan ─────────────────────────────────────────────

USE_CUDA=0 USE_VULKAN=0
CUDA_BIN=""
find_cuda_bin

if has_vendor nvidia && [[ $RUN_DOCKER -eq 0 ]]; then
    step "NVIDIA"
    NV_GEN="$(nvidia_generation)"
    NV_NAMES="$(lspci -d 10de: 2>/dev/null | grep -E 'VGA|3D|Display' | sed -E 's/.*: NVIDIA Corporation //' | paste -sd';' - || true)"
    info "Karte(n): ${NV_NAMES:-unbekannt} (Generation: $NV_GEN)"
    case "$NV_GEN" in
        fermi) warn "Fermi-Karten unterstützt kein aktueller NVIDIA-Treiber mehr; die Karte bleibt ungenutzt." ;;
        kepler) info "Kepler-Karte: nur der Legacy-Treiber 470, kein aktuelles CUDA. Genutzt wird sie über Vulkan." ;;
        maxwell|pascal|volta) info "Ältere Karte: Treiber bis Version 580, CUDA höchstens 12.x (CUDA 13 kennt sie nicht mehr)."
            nvidia_pin_580 ;;
    esac
    if [[ "$NV_GEN" != fermi ]] && have nvidia-smi && nvidia-smi 2>&1 | grep -q "version mismatch"; then
        warn "Der NVIDIA-Treiber wurde gerade aktualisiert, läuft aber noch in der alten Version (Driver/library version mismatch)."
        restart_and_rerun "Ein Neustart ist nötig."
    fi
    if [[ "$NV_GEN" != fermi && -r /proc/driver/nvidia/version ]] && ! have nvidia-smi; then
        info "Der NVIDIA-Treiber läuft, aber nvidia-smi fehlt (das Dashboard zeigt sonst keine GPU-Werte). Installiere es ..."
        install_nvidia_smi || warn "nvidia-smi konnte nicht installiert werden; das Modell läuft trotzdem, nur ohne GPU-Werte im Dashboard."
    fi
    if [[ "$NV_GEN" != fermi ]] && { ! have nvidia-smi || ! nvidia-smi >/dev/null 2>&1; } && [[ ! -r /proc/driver/nvidia/version ]]; then
        warn "Kein funktionierender NVIDIA-Treiber installiert (nur der freie nouveau-Treiber, den llama.cpp nicht nutzt)."
        if ask_yn "NVIDIA-Treiber jetzt installieren? Danach ist ein Neustart nötig." j; then
            install_nvidia_driver "$NV_GEN"
            secure_boot_hint
            restart_and_rerun "Treiber installiert."
        fi
        warn "Ohne NVIDIA-Treiber wird die NVIDIA-Karte nicht genutzt."
    elif [[ "$NV_GEN" != fermi ]]; then
        if have nvidia-smi && nvidia-smi -L 2>/dev/null | grep -q '^GPU'; then
            ok "Treiber: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | paste -sd';' -)"
        elif [[ -r /proc/driver/nvidia/version ]]; then
            # The module is loaded but sees no card: wrong branch or open module
            # for an older card, a failed init, or Secure Boot. The kernel says why.
            warn "Der NVIDIA-Treiber ist geladen ($(head -1 /proc/driver/nvidia/version | grep -o 'Kernel Module.*' | cut -c1-60)), sieht aber keine Karte."
            nv_log="$( (dmesg 2>/dev/null || srun dmesg 2>/dev/null || journalctl -k -b --no-pager 2>/dev/null) | grep -iE 'NVRM|nvidia' | tail -6 || true)"
            [[ -n "$nv_log" ]] && { info "Kernel-Meldungen dazu:"; sed 's/^/        /' <<< "$nv_log"; }
        else
            ok "Treiber: vorhanden"
        fi
        # An older card next to newer ones: a newer driver (or the open module)
        # runs the newer cards and silently skips the older one.
        NV_OLD_OK=0
        if nv_old_gen "$NV_GEN"; then
            drv="$(nvidia_driver_version)" why=""
            if [[ -n "$drv" ]] && (( ${drv%%.*} > 580 )); then why="Treiber ${drv%%.*} unterstützt sie nicht mehr (letzter Zweig: 580)"
            elif nvidia_open_module; then why="das offene Kernel-Modul unterstützt erst Turing und neuer"; fi
            if [[ -z "$why" ]]; then
                NV_OLD_OK=1
            else
                n_pci="$(lspci -d 10de: 2>/dev/null | grep -cE 'VGA|3D|Display' || true)"
                n_smi="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)"
                warn "Die ältere Karte ($NV_GEN) wird nicht genutzt: $why. nvidia-smi sieht $n_smi von $n_pci NVIDIA-Karten."
                info "Treiber 580 mit proprietärem Modul betreibt alle Karten in diesem PC (CUDA höchstens 13.0)."
                info "Das gilt für alle Programme auf diesem PC, die die NVIDIA-Karten nutzen."
                if ask_yn "Auf Treiber 580 (proprietär) wechseln? Danach ist ein Neustart nötig." n; then
                    if nvidia_switch_to_580; then
                        secure_boot_hint
                        restart_and_rerun "Treiber 580 installiert."
                    fi
                    warn "Wechsel nicht möglich: bitte Treiber 580 (proprietär, nicht -open) selbst installieren und das Skript erneut starten."
                fi
                warn "Die ältere Karte bleibt ungenutzt, die übrigen laufen normal."
            fi
        fi
        # CUDA 13 can't build for the older card: prefer an installed CUDA 12,
        # else 12.9 is installed below (only if the card is usable at all).
        CUDA_NEW_BIN="" cuda_m=""
        [[ -n "$CUDA_BIN" ]] && cuda_m="$(cuda_major "$CUDA_BIN")"
        if [[ $NV_OLD_OK -eq 1 && "$BUILD_MODE" != docker && -n "$cuda_m" ]] && (( cuda_m >= 13 )); then
            CUDA_NEW_BIN="$CUDA_BIN"
            find_cuda_bin 12
            if [[ -n "$CUDA_BIN" ]]; then
                info "CUDA $cuda_m kennt die ältere Karte nicht: nehme $CUDA_BIN."
            else
                info "Das vorhandene CUDA $cuda_m kennt die ältere Karte nicht: CUDA 12.9 wird zusätzlich installiert."
            fi
        fi
        if [[ "$BUILD_MODE" == docker && "$NV_GEN" == kepler ]]; then
            info "Kepler-Karten laufen nur über Vulkan: es wird direkt gebaut, nicht im CUDA-Container."
            BUILD_MODE=native
        fi
        if [[ "$BUILD_MODE" == docker ]]; then
            ok "CUDA: wird im Container mitgebaut (kein CUDA-Toolkit auf diesem PC)"
            USE_CUDA=1
        elif [[ -n "$CUDA_BIN" ]]; then
            ok "CUDA-Toolkit: $("$CUDA_BIN/nvcc" --version | grep -o 'release [0-9.]*')"
            USE_CUDA=1
        elif [[ "$NV_GEN" == kepler ]]; then
            USE_VULKAN=1
        else
            # CUDA 13 needs Turing or newer; older cards get the last CUDA 12.
            cuda_pkg=cuda-toolkit
            [[ "$NV_GEN" == maxwell || "$NV_GEN" == pascal || "$NV_GEN" == volta ]] && cuda_pkg=cuda-toolkit-12-9
            vram_mb="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -n | head -1 || echo 0)"
            def=j
            if [[ "$cuda_pkg" != cuda-toolkit ]] && (( ${vram_mb:-0} < 4096 )); then
                info "Die Karte hat nur ${vram_mb} MB und ist älter: CUDA bringt hier wenig gegenüber Vulkan (ca. 4 GB Download)."
                def=n
            fi
            if install_cuda "$cuda_pkg" "$def"; then USE_CUDA=1
            elif [[ "$cuda_pkg" != cuda-toolkit && $NV_OLD_OK -eq 1 ]] && \
                 ask_yn "CUDA 12.9 gibt es hier nicht als Paket (z. B. Ubuntu 26.04: nur CUDA 13). Stattdessen im CUDA-12.9-Container bauen (Docker, ca. 5 GB)?" j; then
                # docker-build.sh picks the 12.9 image for the older card; the programs run on the host as usual
                BUILD_MODE=docker CUDA_BIN="" USE_CUDA=1
                ok "CUDA: wird im CUDA-12.9-Container gebaut (auch die nächtlichen Updates)"
            elif [[ -n "$CUDA_NEW_BIN" ]]; then
                # no CUDA 12: the newer cards keep CUDA 13, build.sh leaves the older one out
                CUDA_BIN="$CUDA_NEW_BIN" USE_CUDA=1
                warn "Ohne CUDA 12.9 bleibt die ältere Karte ungenutzt; die übrigen laufen mit CUDA $(cuda_major "$CUDA_BIN")."
            else
                warn "Ohne CUDA wird die NVIDIA-Karte über Vulkan genutzt (langsamer, aber funktioniert)."
                USE_VULKAN=1
            fi
        fi
    fi
fi
if [[ $RUN_DOCKER -eq 0 ]] && { has_vendor amd || has_vendor intel; }; then USE_VULKAN=1; fi
# Treiber fehlt (NVIDIA-Karte ungenutzt): nichts mehr im Container zu bauen
[[ "$BUILD_MODE" == docker && $USE_CUDA -eq 0 ]] && BUILD_MODE=native

if [[ $USE_VULKAN -eq 1 ]]; then
    step "Vulkan (AMD, Intel$( [[ $USE_CUDA -eq 0 ]] && has_vendor nvidia && echo ", NVIDIA ohne CUDA"))"
    case "$PM" in
        apt)
            if ! apt_has glslc; then
                die "Paket glslc fehlt in ${PRETTY_NAME:-dieser Version} (z. B. Ubuntu 22.04).
       Lösung: Vulkan SDK von LunarG installieren (vulkan.lunarg.com) oder Ubuntu 24.04 verwenden.
       Danach das Skript erneut starten."
            fi
            pkg_install libvulkan-dev glslc spirv-headers mesa-vulkan-drivers vulkan-tools
            # NVIDIA without CUDA runs on Vulkan: Debian packs its Vulkan driver separately
            # (Ubuntu's driver packages bring it along).
            if has_vendor nvidia && have nvidia-smi && apt_has nvidia-vulkan-icd; then
                pkg_install nvidia-vulkan-icd
            fi ;;
        dnf) pkg_install vulkan-loader-devel glslc spirv-headers-devel mesa-vulkan-drivers vulkan-tools ;;
        pacman)
            pk=(vulkan-icd-loader vulkan-headers shaderc spirv-headers vulkan-tools)
            has_vendor amd && pk+=(vulkan-radeon)
            has_vendor intel && pk+=(vulkan-intel)
            pkg_install "${pk[@]}" ;;
    esac
    # GPU-Zugriff für den eigenen Benutzer (der Dienst bekommt ihn selbst).
    if [[ $EUID -ne 0 ]] && ! id -nG | grep -qw render; then
        srun usermod -aG render,video "$(id -un)" || true
        info "Benutzer zu den Gruppen render/video hinzugefügt (wirkt nach neuer Anmeldung)."
    fi
fi

if [[ -z "$BACKENDS" ]]; then
    b=()
    [[ $USE_CUDA -eq 1 ]] && b+=(cuda)
    [[ $USE_VULKAN -eq 1 ]] && b+=(vulkan)
    [[ ${#b[@]} -eq 0 ]] && b=(cpu)
    BACKENDS="$(IFS=,; echo "${b[*]}")"
fi
ok "Backends: $BACKENDS"

# ── 5. Quellcode ─────────────────────────────────────────────────────────────

step "Quellcode"
CHANNEL="${CHANNEL:-$(sed -n 's/^CHANNEL=//p' "$CONF" 2>/dev/null || true)}"
CHANNEL="${CHANNEL:-stable}"
[[ "$CHANNEL" == stable || "$CHANNEL" == main ]] || die "--channel muss stable oder main sein."
CONF_CHANNEL="$CHANNEL"  # without a release yet main is installed, but updates still follow releases
if [[ ! -d "$SRC_DIR/.git" ]]; then
    srun mkdir -p "$PREFIX"
    run $SUDO git clone -q "${LOCAL_SRC:-$REPO_URL}" "$SRC_DIR"
fi
[[ -n "$LOCAL_SRC" ]] && run $SUDO git -C "$SRC_DIR" remote set-url origin "$LOCAL_SRC"
if [[ $DRY -eq 0 ]]; then
    $SUDO git -C "$SRC_DIR" fetch -q --force --tags origin
    $SUDO git -C "$SRC_DIR" fetch -q --force origin +main:refs/remotes/origin/main
fi
if [[ -n "$WANT_VERSION" ]]; then
    REF="v$WANT_VERSION" VER="$WANT_VERSION"
elif [[ "$CHANNEL" == stable ]]; then
    VER="$($SUDO git -C "$SRC_DIR" tag -l 'v*' 2>/dev/null | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -1 | sed 's/^v//' || true)"
    REF="v$VER"
    if [[ -z "$VER" ]]; then
        warn "Das Repo hat noch kein Release (Tag vX.Y.Z): nehme den Stand von main; das erste Release kommt per Update."
        CHANNEL=main
    fi
fi
if [[ -z "${VER:-}" ]]; then
    REF=origin/main
    VER="main-$($SUDO git -C "$SRC_DIR" rev-parse --short=8 origin/main 2>/dev/null || echo unknown)"
fi
run $SUDO git -C "$SRC_DIR" checkout -q --force --detach "$REF"
# Updates kommen aus dem Repo (beim lokalen Klon: weiterhin aus ihm, bis --repo etwas anderes sagt).
[[ -z "$LOCAL_SRC" ]] && run $SUDO git -C "$SRC_DIR" remote set-url origin "$REPO_URL"
ok "Version $VER ($CHANNEL)"

# ── Master als Docker-Container ──────────────────────────────────────────────
# Nur Router: alles steckt im Image (ghcr.io/OWNER/myrmidlm, gebaut von der
# GitHub-CI für jedes Release). Ist es nicht abrufbar (Paket privat, Stand von
# main), wird es hier aus dem Quellcode gebaut. Ein erneuter Start des
# Skripts holt die neueste Version und erstellt den Container neu; Schlüssel
# und Einstellungen bleiben im Volume myrmid-data.
if [[ $RUN_DOCKER -eq 1 ]]; then
    step "Master im Docker-Container"
    install_docker
    owner="$(echo "$REPO_URL" | sed -E 's#^(https?://|git@)github\.com[:/]+([^/]+)/.*#\2#' | tr 'A-Z' 'a-z')"
    [[ "$owner" == */* || "$owner" == "$REPO_URL" ]] && owner=miki84
    IMG="ghcr.io/$owner/myrmidlm:$VER"
    if [[ $DRY -eq 0 ]] && ! $SUDO docker pull -q "$IMG" >/dev/null 2>&1; then
        warn "Image $IMG ist nicht abrufbar: baue es hier aus dem Quellcode (etwa 10 Minuten)."
        IMG="myrmidlm:$VER"
        srun docker build -t "$IMG" "$SRC_DIR"
    fi
    ok "Image: $IMG"
    # Ein nativer Master auf diesem PC: abschalten, Schlüssel und Einstellungen übernehmen
    # (die Hosts kennen seinen Schlüssel).
    if systemctl is-enabled --quiet myrmid-server 2>/dev/null; then
        if ask_yn "Auf diesem PC läuft der Master schon als Dienst. Abschalten und Schlüssel/Einstellungen in den Container übernehmen?" j; then
            srun systemctl disable --now myrmid-server
            if [[ $DRY -eq 0 ]] && ! $SUDO docker volume inspect myrmid-data >/dev/null 2>&1; then
                $SUDO docker volume create myrmid-data >/dev/null
                mp="$($SUDO docker volume inspect -f '{{.Mountpoint}}' myrmid-data)"
                if $SUDO test -d /var/lib/private/myrmid; then
                    $SUDO tar -C /var/lib/private/myrmid --exclude=./models -cf - . | $SUDO tar -C "$mp" -xf -
                    ok "Schlüssel und Einstellungen übernommen."
                fi
            fi
        fi
    fi
    PORT="$(ask "API-Port" "$PORT")"
    if [[ -z "$HOST_SLEEP" ]]; then
        HOST_SLEEP=0
        [[ $YES -eq 0 ]] && HOST_SLEEP="$(ask "Hosts nach wie vielen Minuten ohne Anfrage schlafen legen (0 = nie, später pro Host im Dashboard)" 0)"
    fi
    LAN_IP="$(ip -4 route get 1.1.1.1 2>/dev/null | grep -oP 'src \K[0-9.]+' || true)"
    cargs=(serve -m none --workers off --port "$PORT")
    [[ "${HOST_SLEEP:-0}" != 0 ]] && cargs+=(--host-sleep "$HOST_SLEEP")
    $SUDO docker rm -f myrmid >/dev/null 2>&1 || true
    srun docker run -d --name myrmid --restart unless-stopped --network host \
        -v myrmid-data:/var/lib/myrmid -v myrmid-cache:/var/cache/myrmid "$IMG" "${cargs[@]}"
    KEY=""
    if [[ $DRY -eq 0 ]]; then
        info "Warte auf den API-Key ..."
        for _ in $(seq 1 30); do
            KEY="$($SUDO docker exec myrmid myrmid key 2>/dev/null || true)"
            [[ -n "$KEY" ]] && break
            sleep 2
        done
        $SUDO docker ps --filter name=^myrmid$ --format '{{.Status}}' | grep -q '^Up' \
            || { warn "Der Container läuft nicht. Letzte Meldungen:"; $SUDO docker logs --tail 8 myrmid 2>&1 | sed 's/^/      /'; }
    fi
    if have ufw && $SUDO ufw status 2>/dev/null | grep -q "Status: active"; then
        srun ufw allow "$PORT/tcp"; srun ufw allow 8090/tcp; srun ufw allow 5353/udp
    fi
    URL="http://${LAN_IP:-<IP>}:$PORT/v1"
    echo
    echo "${G}${B}Fertig.${N} Der Master ($VER) läuft im Docker-Container myrmid (nur Router):"
    echo "    Base URL:  $URL"
    echo "    Dashboard: http://${LAN_IP:-<IP>}:8090/  (Anmeldung mit dem API-Key)"
    [[ -n "$KEY" ]] && echo "    API-Key:   $KEY  (auch der Schlüssel für Hosts)"
    echo "Hosts erscheinen im Dashboard, sobald sie im Netz sind: dort Modelle zuweisen."
    echo "Log: sudo docker logs -f myrmid · Update: dieses Skript erneut starten (Hosts folgen von selbst)."
    exit 0
fi

# ── 6. Bauen ─────────────────────────────────────────────────────────────────

REL="$PREFIX/releases/$VER"
step "Bauen (CUDA dauert 15 bis 45 Minuten)"
[[ -n "$CUDA_BIN" ]] && export PATH="$CUDA_BIN:$PATH"
# Ein laufender Dienst hält das Modell im RAM; der Compiler braucht ihn jetzt.
# Bei wenig freiem Speicher Dienste anhalten, am Ende startet das Skript sie neu.
avail_mb=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo 2>/dev/null || echo 0)
if (( avail_mb < 6000 )) && have systemctl; then
    running=()
    for u in myrmid-server myrmid-host myrmid-worker privatelm-server privatelm-host privatelm-worker; do
        systemctl is-active --quiet "$u" 2>/dev/null && running+=("$u")
    done
    if (( ${#running[@]} )); then
        info "Nur ${avail_mb} MB frei: halte ${running[*]} für das Bauen an (startet am Ende wieder)."
        srun systemctl stop "${running[@]}"
        sleep 2
    fi
fi
# A build from before the GPU driver ran (or without its toolkit) has only the CPU: if this run found the GPU's
# backend but that build lacks it, build again instead of keeping it (else updates would stay CPU-only too).
missing_backends() {
    local b miss=()
    for b in ${BACKENDS//,/ }; do
        case "$b" in
            cuda|vulkan|sycl)
                if ! compgen -G "$REL/bin/libggml-$b*" >/dev/null; then miss+=("$b")
                # there, but a library it needs is missing (e.g. libnccl from older container builds): not usable
                elif LD_LIBRARY_PATH="$REL/bin" ldd "$REL/bin/libggml-$b.so" 2>/dev/null | grep -v "libcuda\.so" | grep -q "not found"; then
                    miss+=("$b")
                fi ;;
            rocm) compgen -G "$REL/bin/libggml-hip*" >/dev/null || miss+=("$b") ;;
        esac
    done
    echo "${miss[*]}"
}
REBUILD=0
if [[ -x "$REL/bin/myrmid" && -n "$(missing_backends)" ]]; then
    warn "Version $VER ist gebaut, aber ohne $(missing_backends) (vermutlich vor dem Treiber-Neustart): baue neu, damit die GPU genutzt wird."
    REBUILD=1  # the old build keeps running until the new one is done
fi
if [[ -x "$REL/bin/myrmid" && $REBUILD -eq 0 ]]; then
    ok "Version $VER ist schon gebaut."
else
    srun rm -rf "$REL.part"
    if [[ "$BUILD_MODE" == docker ]]; then
        install_docker
        info "Baue im CUDA-Container (lädt beim ersten Mal das Build-Image von NVIDIA, ca. 5 GB) ..."
        srun env LLAMA_CPP_REPO="$(sed -n 's/^LLAMA_CPP_REPO=//p' "$CONF" 2>/dev/null || true)" \
            bash "$SRC_DIR/node/docker-build.sh" --backends "$BACKENDS" --install "$REL.part"
    else
        srun env PATH="$PATH" bash "$SRC_DIR/node/build.sh" --backends "$BACKENDS" --install "$REL.part"
    fi
    if [[ $DRY -eq 0 ]]; then
        echo "$VER" | $SUDO tee "$REL.part/bin/VERSION" >/dev/null
        if [[ -e "$REL" ]]; then $SUDO rm -rf "$REL.old"; $SUDO mv "$REL" "$REL.old"; fi
        $SUDO mv "$REL.part" "$REL"
        $SUDO rm -rf "$REL.old"
    fi
fi
# Version umschalten (atomar) und den Befehl myrmid für alle bereitstellen.
srun ln -sfn "releases/$VER" "$PREFIX/.current.tmp"
srun mv -T "$PREFIX/.current.tmp" "$PREFIX/current"
srun ln -sfn "$PREFIX/current/bin/myrmid" /usr/local/bin/myrmid
NODE="$PREFIX/current/bin/myrmid"

# Einstellungen für die Updates: woher, welche Backends, automatisch umstellen.
if [[ $DRY -eq 0 ]]; then
    srun mkdir -p /etc/myrmid
    printf '%s\n' "# MyrmidLM (install.sh). Updates: myrmid update; ändern und speichern genügt." \
        "REPO=$REPO_URL" "CHANNEL=$CONF_CHANNEL" "AUTO=$AUTO_UPDATE" "BACKENDS=$BACKENDS" "CUDA_BIN=${CUDA_BIN:-}" \
        "BUILD=$BUILD_MODE" "$(sed -n 's/^BUILD_IMAGE=/BUILD_IMAGE=/p' "$CONF" 2>/dev/null || true)" \
        "$(sed -n 's/^LLAMA_CPP_REPO=/LLAMA_CPP_REPO=/p' "$CONF" 2>/dev/null || true)" \
        | sed '/^$/d' | $SUDO tee "$CONF" >/dev/null
fi

if [[ $DRY -eq 0 ]]; then
    step "Geräte prüfen"
    "$NODE" detect || warn "detect ist fehlgeschlagen, bitte Ausgabe prüfen."
fi

# ── Alte Installation übernehmen ─────────────────────────────────────────────

migrate_old() {
    local had=0 u d
    for u in privatelm-server privatelm-worker privatelm-host privatelm-suspend.path privatelm-role.path privatelm-wol; do
        if [[ -f "/etc/systemd/system/${u%.service}.service" || -f "/etc/systemd/system/$u" ]]; then had=1; fi
    done
    [[ $had -eq 1 || -d "$OLD_PREFIX" ]] || return 0
    step "Alte Installation (privatelm-node) übernehmen"
    for u in privatelm-server privatelm-worker privatelm-host privatelm-suspend.path privatelm-role.path privatelm-wol.service; do
        $SUDO systemctl disable --now "$u" >/dev/null 2>&1 || true
    done
    # Daten der Dienste (DynamicUser: /var/lib/private/NAME): API-Key, Messwerte, Host-Modelle.
    for d in /var/lib/private /var/cache/private /var/lib /var/cache; do
        if [[ -d "$d/privatelm-node" && ! -L "$d/privatelm-node" && ! -e "$d/myrmid" ]]; then
            srun mv "$d/privatelm-node" "$d/myrmid"
        fi
    done
    for d in /var/lib/privatelm-node /var/cache/privatelm-node; do
        [[ -L "$d" ]] && srun rm -f "$d"
    done
    if [[ -f /etc/privatelm-node/cluster_key && ! -f /etc/myrmid/cluster_key ]]; then
        srun mkdir -p /etc/myrmid
        srun mv /etc/privatelm-node/cluster_key /etc/myrmid/cluster_key
    fi
    srun rm -f /etc/systemd/system/privatelm-{server,worker,host,suspend,role,wol}.service \
               /etc/systemd/system/privatelm-{suspend,role}.path /usr/local/sbin/privatelm-role
    srun rmdir /etc/privatelm-node 2>/dev/null || true
    srun rm -rf "$OLD_PREFIX"
    srun systemctl daemon-reload
    ok "Übernommen: Dienste heißen jetzt myrmid-*, Daten liegen unter /var/lib/myrmid."
    info "Der alte Quellordner (z. B. ~/privatelm) wird nicht mehr gebraucht und kann weg."
}
[[ $DRY -eq 1 ]] || migrate_old

# Hilfsdienste aus der Version: Updates (alle), Schlaf und Rollenwechsel (Worker/Host).
install_static_units() {  # install_static_units NAME...
    local n
    for n in "$@"; do
        srun install -m 644 "$PREFIX/current/systemd/$n" "/etc/systemd/system/$n"
    done
    srun systemctl daemon-reload
}
if [[ $DRY -eq 0 ]]; then
    install_static_units myrmid-update.timer myrmid-update.service myrmid-update-request.path myrmid-update-request.service
    srun systemctl enable --now myrmid-update.timer myrmid-update-request.path
    ok "Updates: jede Nacht prüfen und bauen; umgestellt wird vom Master für alle zusammen ($( [[ $AUTO_UPDATE == on ]] && echo automatisch || echo auf Klick im Dashboard))."
fi

# ── 7. Netzwerk ──────────────────────────────────────────────────────────────

LAN_IP="$(ip -4 route get 1.1.1.1 2>/dev/null | grep -oP 'src \K[0-9.]+' || true)"
if [[ -z "$LAN_IP" ]]; then  # ohne iproute2
    LAN_IP="$(python3 -c "import socket; s=socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('192.0.2.1', 9)); print(s.getsockname()[0])" 2>/dev/null || true)"
fi
LAN_NET=""
if [[ -n "$LAN_IP" ]]; then
    cidr="$(ip -o -4 addr show 2>/dev/null | awk -v ip="$LAN_IP" '{split($4,a,"/"); if (a[1]==ip) print $4}' | head -1 || true)"
    [[ -n "$cidr" ]] && LAN_NET="$(python3 -c "import ipaddress,sys; print(ipaddress.ip_interface(sys.argv[1]).network)" "$cidr")"
fi
LAN_NET="${LAN_NET:-192.168.0.0/16}"

open_ports() {  # open_ports QUELLE[,QUELLE...] "50052:50053/tcp" ...  (QUELLE: IP oder Netz)
    local src="$1" p s
    shift
    if have ufw && $SUDO ufw status 2>/dev/null | grep -q "Status: active"; then
        for s in ${src//,/ }; do
            for p in "$@"; do
                srun ufw allow from "$s" to any port "${p%/*}" proto "${p#*/}"
            done
        done
        srun ufw allow 5353/udp
        ok "ufw: Ports nur für $src geöffnet."
    elif have firewall-cmd && systemctl is-active --quiet firewalld; then
        for s in ${src//,/ }; do
            for p in "$@"; do
                srun firewall-cmd --permanent --add-rich-rule="rule family=ipv4 source address=$s port port=$(echo "${p%/*}" | tr : -) protocol=${p#*/} accept"
            done
        done
        srun firewall-cmd --permanent --add-service=mdns
        srun firewall-cmd --reload
        ok "firewalld: Ports nur für $src geöffnet."
    else
        info "Keine aktive Firewall (ufw/firewalld) gefunden. Empfehlung: Ports $(printf '%s ' "$@" | sed 's|/tcp||g; s| $||; s| |, |g') nur für $src freigeben."
    fi
}

# Every LAN address of the master (cable and Wi-Fi): it may switch between them,
# and the firewall must let all of them in. Asks the master's mDNS announcement.
find_master_addrs() {
    [[ -x "$NODE" ]] || return 0
    "$NODE" scan --json --timeout 4 2>/dev/null | python3 -c '
import json, sys
try:
    peers = json.load(sys.stdin)
except ValueError:
    sys.exit(0)
for p in peers:
    if p["kind"] == "server":
        addrs = [a for a in (p["txt"].get("addrs") or "").split(",") if a] or [p["host"]]
        name = p["name"].replace("MyrmidLM ", "").replace("PrivateLM ", "")
        print(name + " " + ",".join(dict.fromkeys(addrs)))
' || true
}

ask_master_ip() {  # sets MASTER_IP (one or more addresses, comma-separated; empty = whole LAN)
    [[ -n "$MASTER_IP" ]] && return 0
    local found name addrs
    found="$(find_master_addrs | head -1)"
    if [[ -n "$found" ]]; then
        name="${found%% *}" addrs="${found#* }"
        info "Master im Netz gefunden: $name ($addrs)"
        if ask_yn "Ports nur für diesen Master öffnen (alle seine Adressen, Kabel und WLAN)?" j; then
            MASTER_IP="$addrs"
            return 0
        fi
    fi
    MASTER_IP="$(ask "IP-Adresse(n) des Masters, mehrere mit Komma (leer = ganzes LAN $LAN_NET)" "")"
}

check_master_ip() {
    local a
    for a in ${MASTER_IP//,/ }; do
        python3 -c "import ipaddress,sys; ipaddress.ip_address(sys.argv[1])" "$a" 2>/dev/null || die "Keine gültige IP-Adresse: $a"
    done
}

# ── 8. Rolle einrichten ──────────────────────────────────────────────────────

write_unit() {  # write_unit NAME BESCHREIBUNG EXECSTART [ZUSÄTZLICHE SERVICE-ZEILEN] [on|off]
    local name="$1" desc="$2" exec="$3" more="${4:-}" active="${5:-on}" unit="/etc/systemd/system/$1.service"
    local content="[Unit]
Description=$desc
After=network-online.target avahi-daemon.service nvidia-persistenced.service systemd-modules-load.service
Wants=network-online.target
# nach einem Neustart kann der Start scheitern, solange der GPU-Treiber lädt: nie endgültig aufgeben
StartLimitIntervalSec=0

[Service]
ExecStart=$exec
DynamicUser=yes
# Anfragen an die Root-Helfer (Schlaf, Rollenwechsel, Update)
RuntimeDirectory=myrmid
RuntimeDirectoryMode=0755
RuntimeDirectoryPreserve=yes
CacheDirectory=myrmid
Environment=XDG_CACHE_HOME=/var/cache/myrmid
StateDirectory=myrmid
Environment=XDG_CONFIG_HOME=/var/lib/myrmid
SupplementaryGroups=video render
Restart=on-failure
RestartSec=5
# Exit 2 = the model doesn't fit: restarting won't help
RestartPreventExitStatus=2
# llama.cpp darf MoE-Experten im RAM festhalten (-lm mlock, probiert der Autotune)
LimitMEMLOCK=infinity${more:+
$more}

[Install]
WantedBy=multi-user.target"
    echo "    ${B}\$${N} schreibe $unit"
    if [[ $DRY -eq 0 ]]; then
        printf '%s\n' "$content" | $SUDO tee "$unit" >/dev/null
        srun systemctl daemon-reload
        if [[ "$active" == on ]]; then
            srun systemctl enable "$name"
            srun systemctl restart "$name"
        else  # set up, but the other role runs
            srun systemctl disable --now "$name" 2>/dev/null || true
        fi
    fi
}

# Wake-on-LAN: der Master weckt diesen PC, wenn er gebraucht wird (nur per Kabel).
enable_wol() {
    local ifc con
    ifc="$(ip -o -4 addr show 2>/dev/null | awk -v ip="${LAN_IP:-}" '$4 ~ "^"ip"/" {print $2; exit}' || true)"
    if [[ -z "$ifc" ]]; then
        warn "Wake-on-LAN: Netzwerkkarte nicht gefunden, übersprungen."
        return
    fi
    if [[ -d "/sys/class/net/$ifc/wireless" ]]; then
        warn "Wake-on-LAN geht nur per Kabel; $ifc ist WLAN. Der Master kann diesen PC nicht wecken."
        return
    fi
    if ! have ethtool || ! $SUDO ethtool "$ifc" 2>/dev/null | grep -q "Supports Wake-on:.*g"; then
        warn "Wake-on-LAN: $ifc unterstützt kein Magic Packet (oder ethtool fehlt)."
        return
    fi
    run $SUDO ethtool -s "$ifc" wol g
    con="$(nmcli -g GENERAL.CONNECTION device show "$ifc" 2>/dev/null || true)"
    if [[ -n "$con" ]]; then
        run $SUDO nmcli connection modify "$con" 802-3-ethernet.wake-on-lan magic
    else
        local unit=/etc/systemd/system/myrmid-wol.service
        if [[ $DRY -eq 0 ]]; then
            printf '%s\n' "[Unit]" "Description=Wake-on-LAN for MyrmidLM on $ifc" "After=network.target" "" \
                "[Service]" "Type=oneshot" "ExecStart=$(command -v ethtool) -s $ifc wol g" "" \
                "[Install]" "WantedBy=multi-user.target" | $SUDO tee "$unit" >/dev/null
            srun systemctl daemon-reload
            srun systemctl enable myrmid-wol.service
        fi
    fi
    ok "Wake-on-LAN an ($ifc). Falls der PC nicht aufwacht: im BIOS die Option Wake on LAN bzw. Power on by PCI-E einschalten."
}

# Worker und Host: Beide Dienste werden eingerichtet, einer läuft. Der Master
# kann im Dashboard umschalten: Der laufende Dienst legt die gewünschte Rolle
# in /run/myrmid/role ab, myrmid-role.path (root) schaltet um.
if [[ "$ROLE" == worker || "$ROLE" == host ]]; then
    step "$( [[ "$ROLE" == worker ]] && echo Worker || echo Host ) einrichten"
    info "Dieser PC bekommt beide Dienste: Worker (leiht GPU/RAM für ein verteiltes Modell) und Host"
    info "(lädt ein ganzes Modell). Einer läuft; umschalten im Dashboard des Masters."
    if [[ -z "$CLUSTER_KEY" ]] && $SUDO test -s /etc/myrmid/cluster_key 2>/dev/null; then
        CLUSTER_KEY="$($SUDO cat /etc/myrmid/cluster_key)"
        ok "API-Key des Masters ist schon hinterlegt."
    fi
    if [[ -z "$CLUSTER_KEY" ]]; then
        info "Den API-Key des Masters musst du nicht eingeben: Sobald der Master diesen PC im Netz sieht,"
        info "nimmt er ihn auf und gibt ihm seinen Schlüssel (danach kann er ihn umschalten und aktualisieren)."
    fi

    worker_args=(worker --cache)
    RAM_NOTE="" WHAT="GPU"
    if [[ "$OLD_ROLE" == worker && -n "$OLD_ARGS" ]] && ask_yn "Bisherige Worker-Einstellungen übernehmen ($OLD_ARGS)?" j; then
        read -ra worker_args <<< "$OLD_ARGS"
        [[ " $OLD_ARGS " == *" --ram "* ]] && RAM_NOTE=", RAM unter ${LAN_IP:-?}:50053"
    elif [[ "$BACKENDS" == cpu ]]; then
        WHAT="RAM/CPU"   # ohne GPU verleiht der Worker ohnehin seinen RAM
        reserve="$( [[ "$ROLE" == worker ]] && ask "GB RAM für diesen PC freihalten" 4 || echo 4)"
        worker_args+=(--ram-reserve "$reserve")
    elif [[ "$ROLE" == host ]] || ask_yn "Als Worker auch den Arbeitsspeicher (RAM) dieses PCs verleihen?" j; then
        reserve="$( [[ "$ROLE" == worker ]] && ask "GB RAM für diesen PC freihalten" 4 || echo 4)"
        worker_args+=(--ram --ram-reserve "$reserve")
        RAM_NOTE=", RAM unter ${LAN_IP:-?}:50053"
    fi
    host_args=(host --models-dir /var/lib/myrmid/models)

    # Die Ports braucht nur der Master (RPC hat keine Anmeldung).
    ask_master_ip
    check_master_ip
    confirm "$( [[ "$ROLE" == worker ]] && echo Worker || echo Host ) einrichten" \
        "Läuft:      myrmid-$ROLE ($( [[ "$ROLE" == worker ]] && echo "verleiht $WHAT${RAM_NOTE:+ und RAM}" || echo "lädt Modelle, die der Master zuweist"))
Firewall:   Ports 50052-50053, 50060, 50070, 8081 offen für ${MASTER_IP:-das ganze LAN ($LAN_NET)}
Aufwecken:  Wake-on-LAN, wenn die Netzwerkkarte es kann
Steuerung:  Rolle, Modelle und Updates im Dashboard des Masters" "Einrichten" "Abbrechen" \
        || die "Abgebrochen. Das Programm ist gebaut: ein neuer Start des Skripts überspringt das Bauen."
    open_ports "${MASTER_IP:-$LAN_NET}" "50052:50053/tcp" "50060/tcp" "50070/tcp" "8081/tcp"
    enable_wol
    # Ohne Key: nur dieser Master darf den PC aufnehmen (sonst jeder, in der ersten Stunde nach dem Start).
    if [[ -z "$CLUSTER_KEY" && -n "$MASTER_IP" ]]; then
        worker_args+=(--pair-from "$MASTER_IP")
        host_args+=(--pair-from "$MASTER_IP")
    fi

    cred=""
    if [[ -n "$CLUSTER_KEY" ]]; then
        if [[ $DRY -eq 0 ]]; then
            srun mkdir -p /etc/myrmid
            printf '%s\n' "$CLUSTER_KEY" | $SUDO tee /etc/myrmid/cluster_key >/dev/null
            srun chmod 600 /etc/myrmid/cluster_key
        fi
        ok "Schlüssel in /etc/myrmid/cluster_key (nur root lesbar, die Dienste bekommen ihn über systemd)."
        cred="LoadCredential=cluster_key:/etc/myrmid/cluster_key"
    fi

    if [[ $DRY -eq 0 ]]; then
        # Standby auf Wunsch des Masters (Host) und Rollenwechsel: kleine Root-Dienste,
        # ausgelöst durch eine Datei, die der Dienst (ohne Root-Rechte) anlegt.
        install_static_units myrmid-suspend.path myrmid-suspend.service myrmid-role.path myrmid-role.service
        srun install -m 755 "$PREFIX/current/systemd/myrmid-role.sh" /usr/local/sbin/myrmid-role
        srun systemctl enable --now myrmid-suspend.path myrmid-role.path
        # Volle CPU-Taktung: die CPU rechnet bei MoE-Modellen die Experten im RAM,
        # Energiesparen kostet dort Tempo. Auf Laptops (Akku) standardmäßig aus.
        if ls /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor >/dev/null 2>&1; then
            install_static_units myrmid-cpu-performance.service
            def=j; ls /sys/class/power_supply/BAT* >/dev/null 2>&1 && def=n
            if systemctl is-enabled --quiet myrmid-cpu-performance 2>/dev/null \
                || ask_yn "CPU immer mit vollem Takt laufen lassen (schneller bei Modellen im RAM, etwas mehr Strom im Leerlauf)?" "$def"; then
                srun systemctl enable --now myrmid-cpu-performance
                ok "CPU-Takt: performance (aus: sudo systemctl disable --now myrmid-cpu-performance)"
            fi
        fi
    fi

    if [[ $SERVICE -eq 1 ]]; then
        other=$( [[ "$ROLE" == worker ]] && echo host || echo worker )
        write_unit myrmid-worker "MyrmidLM Worker (GPU und RAM für den Master)" "$NODE ${worker_args[*]}" "$cred" \
            "$( [[ "$ROLE" == worker ]] && echo on || echo off )"
        write_unit myrmid-host "MyrmidLM Host (ganzes Modell für den Router des Masters)" "$NODE ${host_args[*]}" "$cred" \
            "$( [[ "$ROLE" == host ]] && echo on || echo off )"
        ok "Dienst myrmid-$ROLE läuft und startet künftig automatisch; myrmid-$other ist eingerichtet, aber aus."
        info "Log: journalctl -u myrmid-$ROLE -f"
    else
        if [[ "$ROLE" == worker ]]; then info "Starten mit: $NODE ${worker_args[*]}"
        else info "Starten mit: $NODE ${host_args[*]}"; fi
    fi
    [[ $DRY -eq 0 ]] && { srun "$NODE" update check >/dev/null 2>&1 || true; }
    echo
    if [[ "$ROLE" == worker ]]; then
        echo "${G}${B}Fertig.${N} Dieser PC ist Worker ($VER): $WHAT unter ${LAN_IP:-?}:50052$RAM_NOTE."
        echo "Auf dem Master prüfen mit: myrmid scan"
    else
        echo "${G}${B}Fertig.${N} Dieser PC ist Host ($VER, Steuerung ${LAN_IP:-?}:50070)."
        echo "Im Dashboard des Masters erscheint er im Bereich Hosts: dort ein Modell wählen und auf Laden klicken."
    fi
    if [[ -n "$CLUSTER_KEY" ]]; then
        echo "Rolle und Updates steuert das Dashboard des Masters."
    else
        echo "Der Master nimmt diesen PC in den nächsten Sekunden auf (er muss laufen und im selben Netz sein)."
        echo "Danach steuert er Rolle und Updates im Dashboard. Ohne Master: innerhalb einer Stunde, sonst Dienst neu starten."
    fi
    exit 0
fi

# Master
# Modellauswahl: vorhandene GGUF-Dateien und Katalog, bewertet nach Speicher.
# choose_model big|small  ->  setzt CHOSEN (Pfad; bei small leer = ohne Router)
choose_model() {
    local kind="$1" json tmp sel pick t d
    CHOSEN=""
    if [[ $DRY -eq 1 || ! -x "$NODE" ]]; then
        CHOSEN="$(ask "Pfad zum GGUF-Modell" "")"
        return
    fi
    info "Suche Modelle auf diesem PC und im Katalog (bewertet nach freiem Speicher hier und auf Workern) ..."
    local flags=()
    [[ "$kind" == small ]] && flags+=(--small)
    json="$("$NODE" models --json "${flags[@]}" 2>/dev/null || true)"
    if [[ -z "$json" ]]; then
        warn "Modellliste nicht verfügbar."
        CHOSEN="$(ask "Pfad zum GGUF-Modell" "")"
        return
    fi
    tmp="$(mktemp)"
    printf '%s' "$json" > "$tmp"
    # Einträge als TAG<Tab>BESCHREIBUNG, dazu die erste Zeile: Platz, Empfehlung
    local entries head def
    entries="$(python3 - "$tmp" "$kind" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); kind = sys.argv[2]
fit = {"here": "passt hier", "workers": "nur mit Workern", "too_big": "zu groß", "unknown": "?"}
r = d["recommended"]
print(f"Platz: {d['local_mb']/1024:.1f} GB auf diesem PC" + (f", {d['workers_mb']/1024:.1f} GB auf Workern" if d["workers_mb"] else "")
      + "\t" + ("" if r is None else str(r + 1)))
for i, e in enumerate(d["models"], 1):
    if e.get("error") or e.get("have"):
        continue
    state = fit[e["fit"]] if e.get("arch_ok") is not False else "Architektur fehlt"
    src = "vorhanden" if e["source"] == "local" else "Download"
    star = " *Empfehlung*" if r == i - 1 else ""
    print(f"{i}\t{e['name'][:30]:<30} {e['size_mb']/1024:5.1f} GB, {state}, {src}{star}")
print("p\tEigenen Pfad eingeben")
print("0\tOhne Zweitmodell (kein Router)" if kind == "small" else
      "n\tKein eigenes Modell: nur Router (Modelle laufen auf Hosts)")
PY
)"
    head="$(head -1 <<< "$entries")"
    def="${head#*$'\t'}" head="${head%%$'\t'*}"
    [[ "$kind" == small && -z "$def" ]] && def=0
    if [[ "$kind" == small ]] && python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['local_mb'] < 8192 else 1)" "$tmp"; then
        head="$head
Wenig Speicher auf diesem PC: Ein Zweitmodell würde dem großen Modell RAM wegnehmen. Empfehlung: ohne."
        def=0
    fi
    local -a margs=()
    while IFS=$'\t' read -r t d; do margs+=("$t" "$d"); done < <(tail -n +2 <<< "$entries")
    menu "$( [[ "$kind" == small ]] && echo "Zweitmodell (Router)" || echo "Modell des Masters")" "$head" "${def:-p}" "${margs[@]}"
    sel="$MENU"
    if [[ "$sel" == p ]]; then
        CHOSEN="$(ask "Pfad zum GGUF-Modell" "")"
    elif [[ "$kind" == big && "$sel" == n ]]; then
        CHOSEN="none"
    elif [[ "$kind" == small && "$sel" == 0 ]]; then
        CHOSEN=""
    elif [[ "$sel" =~ ^[0-9]+$ ]]; then
        pick="$(python3 - "$tmp" "$sel" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); i = int(sys.argv[2]) - 1
if not 0 <= i < len(d["models"]) or d["models"][i].get("error"):
    sys.exit(1)
e = d["models"][i]
print("local\t" + e["path"] if e["source"] == "local" else f"catalog\t{e['repo']}:{e['quant']}")
PY
)" || die "Ungültige Auswahl: $sel"
        if [[ "${pick%%$'\t'*}" == local ]]; then
            CHOSEN="${pick#*$'\t'}"
        else
            srun mkdir -p /srv/models
            srun chown "$(id -un)" /srv/models
            info "Lade ${pick#*$'\t'} herunter (wird bei Abbruch beim nächsten Start fortgesetzt) ..."
            CHOSEN="$("$NODE" download "${pick#*$'\t'}" --dir /srv/models | tail -1)" || die "Download fehlgeschlagen"
            ok "Modell geladen: $CHOSEN"
        fi
    else
        die "Ungültige Auswahl: $sel"
    fi
    rm -f "$tmp"
}

step "Master einrichten"
REUSE=0
if [[ "$OLD_ROLE" == master && -n "$OLD_ARGS" && -z "$MODEL" ]]; then
    info "Bisherige Einstellungen: $OLD_ARGS"
    if ask_yn "So übernehmen?" j; then
        REUSE=1
        read -ra args <<< "$OLD_ARGS"
        for ((i = 0; i < ${#args[@]}; i++)); do
            case "${args[i]}" in
                -m|--model) MODEL="${args[i + 1]:-}" ;;
                --port) PORT="${args[i + 1]:-$PORT}" ;;
                --fast-model) FAST_MODEL="${args[i + 1]:-}" ;;
            esac
        done
        [[ "$FAST_MODEL" == "-" ]] && FAST_MODEL=""
        open_ports "$LAN_NET" "$PORT/tcp" "8090/tcp"
    fi
fi
if [[ $REUSE -eq 0 ]]; then
if [[ -z "$MODEL" || "$MODEL" == auto ]]; then
    [[ "$MODEL" == auto ]] && TTY_OK=0
    choose_model big
    MODEL="$CHOSEN"
fi
ROUTER_ONLY=0
if [[ "$MODEL" == none ]]; then
    ROUTER_ONLY=1
    info "Nur Router: Dieser PC lädt kein Modell; im Dashboard Hosts zuweisen (oder später ein Modell einschalten)."
    WORKERS="${WORKERS:-off}"
    [[ "$FAST_MODEL" == "-" ]] && FAST_MODEL=""
else
MODEL="${MODEL/#\~/$HOME}"
[[ $DRY -eq 1 || -f "$MODEL" ]] || die "Modell nicht gefunden: ${MODEL:-(keine Angabe)}"
MODEL="$(realpath -m "$MODEL")"
[[ "$MODEL" != *" "* ]] || die "Der Modellpfad darf keine Leerzeichen enthalten: $MODEL"
fi

# Der Dienst läuft als eigener Benutzer und muss das Modell lesen können.
service_can_read() {
    if [[ $EUID -eq 0 ]]; then runuser -u nobody -- test -r "$1"; else sudo -u nobody test -r "$1"; fi
}
if [[ $ROUTER_ONLY -eq 0 && $SERVICE -eq 1 && $DRY -eq 0 ]] && ! service_can_read "$MODEL" 2>/dev/null; then
    warn "Der Dienst kann $MODEL nicht lesen (Home-Ordner sind meist gesperrt)."
    if ask_yn "Modell nach /srv/models kopieren?" j; then
        srun mkdir -p /srv/models
        srun cp "$MODEL" /srv/models/
        MODEL="/srv/models/$(basename "$MODEL")"
        srun chmod 644 "$MODEL"
        ok "Modell liegt jetzt unter $MODEL"
    else
        warn "Dann bitte Leserechte selbst setzen, sonst startet der Dienst nicht."
    fi
fi

if [[ -z "$WORKERS" ]]; then
    menu "Worker" "Welche Worker soll der Master nutzen?" auto \
        auto "auto: nur wo sie nötig sind oder es schneller machen (empfohlen)" \
        all "all: jeder Worker mit freiem Platz (schnellste zuerst)" \
        off "off: keine" \
        list "Feste Liste eingeben (IP:Port, mehrere mit Komma)"
    WORKERS="$MENU"
    [[ "$WORKERS" == list ]] && WORKERS="$(ask "Worker, z. B. 192.168.1.20:50052,192.168.1.20:50053" "auto")"
fi
PORT="$(ask "API-Port" "$PORT")"
MTP=0
if [[ $DRY -eq 0 && $ROUTER_ONLY -eq 0 ]] && python3 - "$MODEL" <<'PY' 2>/dev/null; then
import struct, sys
f = open(sys.argv[1], "rb")
assert f.read(4) == b"GGUF"
_, _, n_kv = struct.unpack("<IQQ", f.read(20))
sc = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def rs():
    (n,) = struct.unpack("<Q", f.read(8)); return f.read(n).decode("utf-8", "replace")
def rv(t):
    if t in sc: return f.read(sc[t])
    if t == 8: return rs()
    et, n = struct.unpack("<IQ", f.read(12))
    if et in sc: f.seek(sc[et] * n, 1)
    else: [rv(et) for _ in range(n)]
for _ in range(n_kv):
    k = rs(); (t,) = struct.unpack("<I", f.read(4)); v = rv(t)
    if k.endswith(".nextn_predict_layers") and int.from_bytes(v, "little") > 0: sys.exit(0)
sys.exit(1)
PY
    info "Das Modell bringt MTP-Layer mit (schneller durch Vorausraten mehrerer Tokens)."
    MTP="$(ask "MTP-Tiefe (0 = aus; beste Tiefe später mit: myrmid tune-mtp)" 1)"
fi
open_ports "$LAN_NET" "$PORT/tcp" "8090/tcp"

# Router: ein kleines, schnelles Modell beantwortet einfache Anfragen sofort.
if [[ "$FAST_MODEL" == "-" ]]; then
    echo
    info "Optional: ein kleines Zweitmodell (1 bis 4B) für kurze, einfache Anfragen."
    info "Ein Router verteilt dann automatisch; im Dashboard ein- und ausschaltbar."
    if [[ $YES -eq 1 ]]; then
        FAST_MODEL=""   # ohne Rückfrage kein Router; mit --fast-model DATEI|auto einschalten
    else
        choose_model small
        FAST_MODEL="$CHOSEN"
    fi
elif [[ "$FAST_MODEL" == auto ]]; then
    TTY_OK=0
    choose_model small
    FAST_MODEL="$CHOSEN"
fi
FAST_MODEL="${FAST_MODEL/#\~/$HOME}"
if [[ -n "$FAST_MODEL" ]]; then
    [[ $DRY -eq 1 || -f "$FAST_MODEL" ]] || die "Modell nicht gefunden: $FAST_MODEL"
    FAST_MODEL="$(realpath -m "$FAST_MODEL")"
    if [[ $SERVICE -eq 1 && $DRY -eq 0 ]] && ! service_can_read "$FAST_MODEL" 2>/dev/null; then
        srun mkdir -p /srv/models
        srun cp "$FAST_MODEL" /srv/models/
        FAST_MODEL="/srv/models/$(basename "$FAST_MODEL")"
        srun chmod 644 "$FAST_MODEL"
        ok "Kleines Modell liegt jetzt unter $FAST_MODEL"
    fi
fi

# Entwurfsmodell: ein kleines Modell derselben Familie schreibt vor, das große prüft nur.
[[ $ROUTER_ONLY -eq 1 && -z "$DRAFT" ]] && DRAFT=off  # nur Router: kein eigenes Modell, nichts zu beschleunigen
if [[ "${MTP:-0}" == 0 && -z "$DRAFT" ]]; then
    echo
    info "Optional: Entwurfsmodell (ein kleines Modell derselben Familie, z. B. 0,6B zu 32B)."
    info "Es schreibt ein paar Tokens vor, das große Modell prüft sie in einem Durchgang: oft 1,5- bis 2-mal so schnell,"
    info "besonders wenn das Modell über das Netz verteilt ist. Wird bei Bedarf heruntergeladen (unter 1 GB)."
    if [[ $YES -eq 1 ]]; then DRAFT=off; elif ask_yn "Entwurfsmodell nutzen?" j; then DRAFT=auto; else DRAFT=off; fi
fi
if [[ -z "$HOST_SLEEP" ]]; then
    HOST_SLEEP=0
    [[ $YES -eq 0 ]] && HOST_SLEEP="$(ask "Hosts nach wie vielen Minuten ohne Anfrage schlafen legen (0 = nie, später pro Host im Dashboard)" 0)"
fi

fi
if [[ $REUSE -eq 0 ]]; then
args=(serve -m "$MODEL" --workers "$WORKERS" --port "$PORT")
[[ -n "$FAST_MODEL" ]] && args+=(--fast-model "$FAST_MODEL")
[[ "${MTP:-0}" != 0 ]] && args+=(--mtp "$MTP")
[[ -n "$DRAFT" && "$DRAFT" != off ]] && args+=(--draft-model "$DRAFT")
[[ "${HOST_SLEEP:-0}" != 0 ]] && args+=(--host-sleep "$HOST_SLEEP")
fi
if [[ $REUSE -eq 0 ]]; then
    plan="Modell:       $( [[ $ROUTER_ONLY -eq 1 ]] && echo "keins (nur Router)" || basename "$MODEL")
Worker:       $WORKERS
API-Port:     $PORT (Dashboard 8090)
Zweitmodell:  $( [[ -n "$FAST_MODEL" ]] && basename "$FAST_MODEL" || echo "keins")
Entwurf/MTP:  $( [[ "${MTP:-0}" != 0 ]] && echo "MTP-Tiefe $MTP" || { [[ "${DRAFT:-off}" != off ]] && echo "Entwurfsmodell automatisch" || echo "aus"; })
Hosts schlafen: $( [[ "${HOST_SLEEP:-0}" != 0 ]] && echo "nach $HOST_SLEEP Minuten" || echo "nie")"
    confirm "Master einrichten" "$plan" "Einrichten" "Abbrechen" \
        || die "Abgebrochen. Das Programm ist gebaut: ein neuer Start des Skripts überspringt das Bauen."
fi
# Der Master lief bisher im Docker-Container: der wird jetzt ersetzt.
if [[ $DRY -eq 0 ]] && have docker && $SUDO docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx myrmid; then
    if ask_yn "Der Master läuft auch als Docker-Container myrmid. Den Container entfernen (das Volume bleibt)?" j; then
        srun docker rm -f myrmid
    fi
fi
if [[ $SERVICE -eq 1 ]]; then
    write_unit myrmid-server "MyrmidLM Server (Modell als OpenAI-API)" "$NODE ${args[*]}"
    ok "Dienst myrmid-server läuft und startet künftig automatisch."
    KEYFILE=/var/lib/myrmid/myrmid/api_key
    if [[ $DRY -eq 0 ]]; then
        info "Warte auf den API-Key ..."
        for _ in $(seq 1 30); do $SUDO test -s "$KEYFILE" && break; sleep 2; done
        KEY="$($SUDO cat "$KEYFILE" 2>/dev/null || true)"
    fi
    info "Log (Ladefortschritt, Plan): journalctl -u myrmid-server -f"
    if [[ $DRY -eq 0 ]]; then
        sleep 8
        if ! systemctl is-active --quiet myrmid-server; then
            warn "Der Dienst läuft nicht. Letzte Meldungen:"
            $SUDO journalctl -u myrmid-server -n 6 --no-pager -o cat | sed 's/^/      /'
        elif $SUDO journalctl -u myrmid-server -n 40 --no-pager -o cat | grep -q "Waiting for workers"; then
            warn "Das Modell passt auf diesen PC allein nicht. Der Dienst wartet auf Worker und startet von selbst, sobald genug im Netz sind (Dashboard: Port 8090)."
        fi
    fi
else
    info "Starten mit: $NODE ${args[*]}"
    info "Der API-Key und der QR-Code erscheinen dann im Terminal."
    KEY=""
fi

[[ $DRY -eq 0 ]] && { srun "$NODE" update check >/dev/null 2>&1 || true; }
URL="http://${LAN_IP:-<IP>}:$PORT/v1"
NAME="$(basename "$MODEL" .gguf)"
echo
echo "${G}${B}Fertig.${N} Der Master ($VER) stellt das Modell bereit:"
echo "    Base URL:  $URL"
echo "    Dashboard: http://${LAN_IP:-<IP>}:8090/  (Anmeldung mit dem API-Key)"
echo "    Modell:    $NAME"
[[ -n "$FAST_MODEL" ]] && echo "    Router:    an (schnelles Modell: $(basename "$FAST_MODEL" .gguf)); Modellname für Clients: myrmid"
[[ -n "${KEY:-}" ]] && echo "    API-Key:   $KEY  (auch der Schlüssel für Hosts)"
if [[ -n "${KEY:-}" ]] && have qrencode; then
    QR="$(python3 -c "import sys,urllib.parse as u; print('privatelm://server?' + u.urlencode({'url':sys.argv[1],'key':sys.argv[2],'model':sys.argv[3],'name':sys.argv[4]}))" \
        "$URL" "$KEY" "$NAME" "$(hostname)")"
    echo
    echo "    QR-Code für die App (Phone cluster > Scan PC QR code):"
    qrencode -t ANSIUTF8 "$QR"
fi
echo "Das erste Laden kann je nach Modell und Workern einige Minuten dauern."
echo "Den Plan (Layer pro Gerät, geschätzte Token/s) zeigt: journalctl -u myrmid-server"
echo "Messen, sobald das Modell geladen ist: myrmid bench"
echo "Updates: Dashboard, Bereich Version (oder: myrmid update)."
