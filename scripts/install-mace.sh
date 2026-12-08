#!/usr/bin/env bash
# Install MACE from a release tag on a Linux cluster (run it on a dev or compute node, not the login gateway).
#
#   bash install-mace.sh [--tag vX.Y.Z[-preview]] [--preview] [--dir DIR] [--modules "A B"] [--yes] [--dry-run]
#   bash install-mace.sh --shared ROOT [--tag ...] [--make-default] [--contact TEXT] [--modules "A B"]
#
# Personal install: git clone the tag into DIR (default ~/MACE; a full clone, so `mace update` keeps working),
# module load (--modules, else the Python modules of MACE's site settings), pip install --user only what the
# module Python lacks, setup_mace.py --add-to-path, then an import check and the read-only status check.
#
# --shared ROOT (a group install, for the person who maintains it): ROOT/mace/VERSION/ holds a read-only
# checkout with its own site-packages, and ROOT/modulefiles/mace/VERSION.lua loads it. A version is never
# changed in place; the "default" module version moves only with --make-default. Students run
# `module use ROOT/modulefiles; module load mace`. `mace update` refuses a folder with a
# .mace-install.json marker, which this mode writes.
set -Eeuo pipefail      # -E: the ERR trap of shared() also sees a failure inside a function

REPO_URL="https://github.com/DjokicMa/MACE.git"
PYTHON="${MACE_INSTALL_PYTHON:-python3}"

TAG="" PREVIEW=0 REPO="$REPO_URL" DIR="$HOME/MACE" MODULES=""
SHARED="" MAKE_DEFAULT=0 CONTACT="" DRY=0 YES=0

# Without --modules: the Python modules MACE's own job scripts load, read from the clone with this node's
# python3 (before any module load) and its standard library only. MACE's site loader gives them: the
# [modules] python of your or your group's site.toml, else DEFAULTS["python"] of mace/submission/site.py
# (the one home of the built-in names). A python3 too old for the site loader (it needs 3.7; reading a
# site.toml needs 3.11, else the loader refuses) reads DEFAULTS["python"] with ast.literal_eval and says so.
# -B: the clone gets no bytecode of this python3 (the module Python compiles it later).
SITE_MODULES_PY='
import ast, re, sys
src = sys.argv[1]
sys.path.insert(0, src)
try:
    from mace.submission import site as S
except Exception as exc:
    S, why = None, exc
if S is not None:
    try:
        s = S.load()
    except S.SiteConfigError as exc:
        sys.exit("install-mace: the site settings: %s" % exc)
    for w in s.warnings:
        sys.stderr.write("install-mace: the site settings: %s\n" % w)
    print(" ".join(s.python))
    sys.exit(0)
try:
    with open(src + "/mace/submission/site.py", encoding="utf-8") as f:
        block = re.search(r"^DEFAULTS\b[^=\n]*=\s*(\{.*?^\})", f.read(), re.M | re.S).group(1)
    mods = ast.literal_eval(block)["python"]
except Exception as exc:
    sys.exit("install-mace: no built-in Python modules in %s/mace/submission/site.py (%s)" % (src, exc))
sys.stderr.write("install-mace: this python3 cannot run the site loader of MACE (%s: %s), so no site.toml "
                 "[modules] python is read: the built-in Python modules of mace/submission/site.py\n"
                 % (type(why).__name__, why))
print(" ".join(mods))
'

HALF=""     # a folder this run made and has not finished: its cleanup line is printed on a failure
half_made() {
    # once, from the main shell (with -E the ERR trap also runs in a failing subshell)
    [ "$BASH_SUBSHELL" = 0 ] && [ -n "$HALF" ] && [ -e "$HALF" ] || return 0
    echo "install-mace: $HALF is half made; remove it by its exact path before you try again:" >&2
    echo "  chmod -R u+w $(printf '%q' "$HALF") && rm -rf $(printf '%q' "$HALF")" >&2
    HALF=""
}
die() { echo "install-mace: $*" >&2; half_made; exit 2; }
say() { echo "$*"; }

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    cat <<'EOF'

Options:
  --tag TAG        release tag to install (default: the newest release tag of the repository)
  --preview        with no --tag: also consider -preview tags
  --repo URL       repository to clone (default: the GitHub URL of MACE)
  --dir DIR        personal install folder (default: ~/MACE); must be missing or empty
  --modules "..."  modules to load, in order (default: the Python modules MACE's job scripts load: [modules]
                   python of your or your group's site.toml, else MACE's built-in ones; module spider Python)
  --shared ROOT    group install under ROOT (see above)
  --make-default   with --shared: make this version the default module version
  --contact TEXT   with --shared: who students ask (default: you)
  --dry-run        print every command and run none (read-only queries to the repository still run)
  --yes            do not ask before pip install or before a shared ROOT that is not setgid
  --help           this text
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --tag) [ $# -ge 2 ] || die "--tag needs a value"; TAG="$2"; shift 2 ;;
        --preview) PREVIEW=1; shift ;;
        --repo) [ $# -ge 2 ] || die "--repo needs a value"; REPO="$2"; shift 2 ;;
        --dir) [ $# -ge 2 ] || die "--dir needs a value"; DIR="$2"; shift 2 ;;
        --modules) [ $# -ge 2 ] || die "--modules needs a value"; MODULES="$2"; shift 2 ;;
        --shared) [ $# -ge 2 ] || die "--shared needs a folder"; SHARED="$2"; shift 2 ;;
        --make-default) MAKE_DEFAULT=1; shift ;;
        --contact) [ $# -ge 2 ] || die "--contact needs a value"; CONTACT="$2"; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --yes|-y) YES=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
done

case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) die "run this on the cluster (a dev node), not on Windows" ;;
esac
[ -z "$SHARED" ] && [ "$MAKE_DEFAULT" = 1 ] && die "--make-default needs --shared"
[ -z "$SHARED" ] && [ -n "$CONTACT" ] && die "--contact needs --shared"
# --contact and --modules go into the marker (JSON) and the modulefile (Lua, help([[...]])): one line, no ]]
for v in "$CONTACT" "$MODULES"; do
    if [[ "$v" == *[[:cntrl:]]* || "$v" == *']]'* ]]; then
        die "--contact and --modules must be one line without control characters or ]] (they go into the marker and the modulefile): $(printf '%q' "$v")"
    fi
done

# Run (or, with --dry-run, only print) a command.
run() {
    if [ "$DRY" = 1 ]; then
        printf '+'; printf ' %q' "$@"; printf '\n'
    else
        "$@"
    fi
}

NODE_HINT="this node serves no software modules (a login gateway?): ssh to a dev node first"
if [ "$DRY" = 0 ]; then
    type module >/dev/null 2>&1 || die "no 'module' command: $NODE_HINT (or start a login shell: bash -l)"
fi
LOADED=0
load_modules() {   # load_modules CHECKOUT: --modules, else the Python modules of that checkout's site settings
    if [ -z "$MODULES" ]; then
        if [ "$DRY" = 1 ]; then
            say "+ module load <the Python modules of $TAG's site settings: [modules] python, else DEFAULTS[\"python\"]>"
            return 0
        fi
        if ! MODULES=$(python3 -I -B -c "$SITE_MODULES_PY" "$1") || [ -z "$MODULES" ]; then
            die "cannot tell which Python modules to load (above): pass --modules \"<Python module> <its Python-bundle module>\" (module spider Python)"
        fi
        say "Python modules (MACE's site settings): $MODULES"
    fi
    # shellcheck disable=SC2086  # MODULES is a space-separated list of module names
    run module load $MODULES || die "module load $MODULES failed: $NODE_HINT"
    LOADED=1
}
# names given: load them before anything is cloned (a node without them stops here)
[ -z "$MODULES" ] || load_modules ""

# ---- which tag
TAG_PATTERN='^v[0-9]+\.[0-9]+\.[0-9]+(-preview)?$'
if [ -n "$TAG" ]; then
    [[ "$TAG" =~ $TAG_PATTERN ]] || die "not a MACE release tag (vX.Y.Z or vX.Y.Z-preview): $TAG"
else
    tags=$(git ls-remote --tags --refs -- "$REPO" | sed 's#.*refs/tags/##' | grep -E "$TAG_PATTERN" || true)
    [ "$PREVIEW" = 1 ] || tags=$(printf '%s\n' "$tags" | grep -v -- '-preview$' || true)
    # a final is newer than its own preview: -preview sorts as .0 and a final as .1
    TAG=$(printf '%s\n' "$tags" | while read -r t; do
        [ -n "$t" ] || continue
        k="${t#v}"
        case "$k" in *-preview) k="${k%-preview}.0" ;; *) k="$k.1" ;; esac
        printf '%s %s\n' "$k" "$t"
    done | sort -t. -k1,1n -k2,2n -k3,3n -k4,4n | tail -n 1 | cut -d' ' -f2)
    [ -n "$TAG" ] || die "no release tag found in $REPO"
    say "Newest tag: $TAG"
fi
VERSION="${TAG#v}"

# ---- requirements the module Python lacks (presence only: a version pin is pip's job)
import_name() {
    case "$1" in
        pyyaml) echo yaml ;;
        pillow) echo PIL ;;
        scikit-learn) echo sklearn ;;
        beautifulsoup4) echo bs4 ;;
        opencv-python*) echo cv2 ;;
        python-dateutil) echo dateutil ;;
        *) echo "${1//-/_}" ;;
    esac
}

MISSING=()
find_missing() {   # find_missing REQUIREMENTS_FILE [PYTHONPATH]
    MISSING=()
    local line spec name
    while IFS= read -r line || [ -n "$line" ]; do
        spec=$(printf '%s' "$line" | sed -e 's/[[:space:]]#.*$//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')
        case "$spec" in ''|'#'*|-*) continue ;; esac
        name=$(printf '%s' "$spec" | sed -E 's/[][<>=!~; ].*$//' | tr '[:upper:]' '[:lower:]')
        [ -n "$name" ] || continue
        if ! PYTHONPATH="${2:-}${2:+:}${PYTHONPATH:-}" "$PYTHON" -c "import $(import_name "$name")" >/dev/null 2>&1; then
            MISSING+=("$spec")
        fi
    done < "$1"
}

confirm() {
    [ "$YES" = 1 ] && return 0
    [ -t 0 ] || die "$1 (not asking without a terminal: pass --yes)"
    local a; read -r -p "$1 [y/N] " a
    case "$a" in y|Y|yes|YES) return 0 ;; *) die "stopped by you" ;; esac
}

# The status check runs in an empty folder of its own, with its database and queue state there: run from
# the installer's folder it would open (and migrate) a materials.db there and leave .queue_locks/ beside it.
status_check() {   # status_check CHECKOUT PYTHONPATH (absolute paths)
    local py="$PYTHON" chk rc=0
    case "$py" in /*) ;; */*) py="$PWD/$py" ;; esac
    chk=$(mktemp -d) || return 1
    (cd -- "$chk" && MACE_QUEUE_STATE_DIR="$chk/state" PYTHONPATH="$2" "$py" "$1/mace/queue/manager.py" \
        --callback-mode status_check --db-path "$chk/materials.db") || rc=$?
    rm -rf -- "$chk"
    return "$rc"
}

# ---- personal install (4a)
personal() {
    if [ -e "$DIR" ] && [ -n "$(ls -A "$DIR" 2>/dev/null || true)" ]; then
        die "$DIR exists and is not empty: use another --dir, or update it with: mace update"
    fi
    HALF="$DIR"
    trap half_made ERR
    run git -c advice.detachedHead=false clone --quiet --branch "$TAG" -- "$REPO" "$DIR"
    [ "$LOADED" = 1 ] || load_modules "$DIR"
    [ "$DRY" = 1 ] && { say "(dry run: nothing installed)"; return 0; }
    find_missing "$DIR/requirements.txt"
    if [ "${#MISSING[@]}" -gt 0 ]; then
        say "Missing from the module Python: ${MISSING[*]}"
        confirm "pip install --user these into ~/.local?"
        "$PYTHON" -m pip install --user "${MISSING[@]}"
    fi
    # setup_mace.py asks which shell's rc file to change unless told (no question without a terminal)
    local sh=()
    case "${SHELL##*/}" in bash|zsh) sh=(--shell "${SHELL##*/}") ;; esac
    (cd "$DIR" && "$PYTHON" setup_mace.py --add-to-path ${sh[@]+"${sh[@]}"})
    HALF=""
    trap - ERR
    find_missing "$DIR/requirements.txt"
    local bad=0
    if [ "${#MISSING[@]}" -gt 0 ]; then say "Still missing: ${MISSING[*]}" >&2; bad=1; fi
    # this shell has not read the rc file setup_mace.py changed: the checkout goes on PYTHONPATH here
    local abs
    abs=$(cd -- "$DIR" && pwd -P)
    status_check "$abs" "$abs${PYTHONPATH:+:$PYTHONPATH}" || { say "status check failed" >&2; bad=1; }
    say ""
    say "MACE $VERSION is in $DIR. Open a new shell (or: source ~/.bashrc), then try: mace --help"
    say "From your computer, run MACE's GUI on a node with:"
    say "  mace gui connect --gateway YOU@GATEWAY --setup 'module load ${MODULES}' ..."
    [ "$bad" = 0 ] || die "installed, but a check above failed"
}

# ---- shared versioned group install (4b)
json_str() { local s="$1"; s=${s//\\/\\\\}; s=${s//\"/\\\"}; printf '"%s"' "$s"; }
lua_str() { json_str "$1"; }

shared() {
    local root="$SHARED" vdir mod modules_lua="" m me now commit
    # students have neither your ~/.local nor your PYTHONPATH: what the module Python lacks without them goes
    # into the version's site-packages, and the status check sees what a student sees
    export PYTHONNOUSERSITE=1
    unset PYTHONPATH
    umask 002
    say "umask is now 002 (group-writable while installing; the version folder is made read-only at the end)"
    [ -d "$root" ] || die "$root is not a folder"
    root=$(cd -- "$root" >/dev/null && pwd -P)
    if [ ! -g "$root" ]; then
        say "warning: $root is not setgid (files would get your primary group, not the folder's)" >&2
        confirm "install there anyway?"
    fi
    vdir="$root/mace/$VERSION"
    [ ! -e "$vdir" ] || die "$vdir exists: versions are never changed in place; remove it by its exact path (chmod -R u+w first) or install another tag"
    mod="$root/modulefiles/mace/$VERSION.lua"
    run mkdir -p "$root/mace" "$root/modulefiles/mace"
    HALF="$vdir"
    trap half_made ERR      # printed, never run: the maintainer removes a version by hand
    run git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$TAG" -- "$REPO" "$vdir"
    [ "$LOADED" = 1 ] || load_modules "$vdir"
    if [ "$DRY" = 1 ]; then
        say "+ pip install --target $vdir/site-packages <requirements the module Python lacks>"
        say "+ python -m compileall -q $vdir"
        say "+ write $vdir/.mace-install.json and $mod; chmod -R a-w $vdir"
        return 0
    fi
    mkdir -p "$vdir/site-packages" "$vdir/bin"
    find_missing "$vdir/requirements.txt"
    if [ "${#MISSING[@]}" -gt 0 ]; then
        say "Missing from the module Python: ${MISSING[*]}"
        confirm "pip install these into $vdir/site-packages?"
        "$PYTHON" -m pip install --target "$vdir/site-packages" "${MISSING[@]}"
    fi
    ln -s ../mace_cli "$vdir/bin/mace"
    "$PYTHON" -m compileall -q "$vdir"
    commit=$(git -C "$vdir" rev-parse HEAD)
    me="${USER:-$(id -un)}"
    now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    {
        printf '{\n  "schema": "mace.install/1",\n  "kind": "shared",\n'
        printf '  "version": %s,\n  "tag": %s,\n  "commit": %s,\n  "root": %s,\n' \
            "$(json_str "$VERSION")" "$(json_str "$TAG")" "$(json_str "$commit")" "$(json_str "$root")"
        printf '  "maintainer": %s,\n  "contact": %s,\n  "installed_utc": %s\n}\n' \
            "$(json_str "$me")" "$(json_str "${CONTACT:-$me}")" "$(json_str "$now")"
    } > "$vdir/.mace-install.json"
    "$PYTHON" -c 'import json,sys; json.load(open(sys.argv[1]))' "$vdir/.mace-install.json" ||
        die "$vdir/.mace-install.json is not valid JSON (a bug in this script): nothing was made read-only"
    chmod -R a-w "$vdir"
    HALF=""
    trap - ERR
    # the status check runs on the read-only folder: anything it would write there fails here, not later
    local bad=0
    status_check "$vdir" "$vdir/site-packages:$vdir:${PYTHONPATH:-}" || { say "status check failed" >&2; bad=1; }
    for m in $MODULES; do modules_lua+="load($(lua_str "$m"))"$'\n'; done
    {
        printf -- '-- MACE %s, installed by %s (scripts/install-mace.sh --shared)\n' "$VERSION" "$me"
        printf 'whatis("MACE %s: Mendoza Automated CRYSTAL Engine")\n' "$VERSION"
        printf 'help([[MACE %s. Contact: %s. Needs: %s]])\n' "$VERSION" "${CONTACT:-$me}" "$MODULES"
        printf '%s' "$modules_lua"
        printf 'setenv("MACE_HOME", %s)\n' "$(lua_str "$vdir")"
        printf 'prepend_path("PATH", %s)\n' "$(lua_str "$vdir")"
        printf 'prepend_path("PATH", %s)\n' "$(lua_str "$vdir/bin")"
        printf 'prepend_path("PYTHONPATH", %s)\n' "$(lua_str "$vdir/site-packages")"
        printf 'prepend_path("PYTHONPATH", %s)\n' "$(lua_str "$vdir")"
    } > "$mod"
    # a version whose check failed never becomes the default
    if [ "$bad" = 0 ] && { [ "$MAKE_DEFAULT" = 1 ] || [ ! -e "$root/modulefiles/mace/default" ]; }; then
        ln -sfn "$VERSION.lua" "$root/modulefiles/mace/default"
        say "default module version: $VERSION"
    fi
    say ""
    say "MACE $VERSION is installed read-only in $vdir"
    say "Students: module use $root/modulefiles; module load mace"
    say "  and for mace gui connect: --setup 'module use $root/modulefiles; module load mace'"
    say "To remove this version later: chmod -R u+w $(printf '%q' "$vdir") && rm -rf $(printf '%q' "$vdir") (and its .lua)"
    [ "$bad" = 0 ] || die "installed, but the status check failed"
}

if [ -n "$SHARED" ]; then shared; else personal; fi
