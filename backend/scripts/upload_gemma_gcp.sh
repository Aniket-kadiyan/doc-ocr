#!/usr/bin/env bash
# Puts the fine-tuned Gemma on the Google Cloud VM, ready for backend/gcp_vlm.py
# to start. Run on the Mac, with gcloud signed in and the phongbk ssh host set up:
#
#   gcloud auth login
#   bash backend/scripts/upload_gemma_gcp.sh
#
# The 10 GB go straight from phongbk to the VM. For that phongbk gets a new ssh
# key that can only write into the model's folder; it is removed at the end.
# Safe to run again: a broken upload carries on where it stopped. The Qwen
# weights and services on the VM are left in place, and the gateway then takes
# requests for either model (its old file is kept as .before-gemma).

set -euo pipefail

SOURCE=/mnt/HDD1/phongbk/jain_gdt/models/gemma4-12b-gdt-W4A16-gptq
KEY=/mnt/HDD1/phongbk/jain_gdt/tmp/gcp_upload_key
TARGET=/home/aniket/qwen-vllm/gemma-gdt-w4a16
VENV=/home/aniket/qwen-vllm/venv
GATEWAY=/home/aniket/qwen-service/qtracx_gateway.py
VM=(qwen-gdt-t4 --zone=asia-south1-b --project=qtracx)
HERE="$(cd "$(dirname "$0")" && pwd)"

vm() { gcloud compute ssh "aniket@${VM[0]}" "${VM[@]:1}" --quiet --command="$1"; }

echo "== VM"
if [ "$(gcloud compute instances describe "${VM[@]}" --format='value(status)')" != RUNNING ]; then
    gcloud compute instances start "${VM[@]}"
fi
for attempt in $(seq 12); do
    vm true 2>/dev/null && break
    [ "$attempt" = 12 ] && { echo "the VM does not answer ssh" >&2; exit 1; }
    sleep 10
done
IP="$(gcloud compute instances describe "${VM[@]}" --format='value(networkInterfaces[0].accessConfigs[0].natIP)')"

echo "== checks"
vm "set -e
command -v rrsync >/dev/null || { echo 'no rrsync on the VM: sudo apt install rsync' >&2; exit 1; }
$VENV/bin/python -c 'from transformers import CONFIG_MAPPING; CONFIG_MAPPING[\"gemma4_unified\"]' ||
    { echo 'the VM transformers does not know gemma4_unified' >&2; exit 1; }
mkdir -p $TARGET ~/.ssh
free=\$(( \$(df --output=avail -BM $TARGET | tail -1 | tr -dc 0-9) + \$(du -sm $TARGET | cut -f1) ))
[ \$free -gt 12000 ] || { echo \"only \$free MB free on the VM, 12000 needed\" >&2; exit 1; }"

echo "== upload"
cleanup() {
    ssh phongbk "rm -f $KEY $KEY.pub $KEY.hosts" || echo "remove $KEY on phongbk by hand" >&2
    vm "sed -i '/ gemma-upload\$/d' ~/.ssh/authorized_keys" ||
        echo "remove the gemma-upload line from aniket's authorized_keys by hand" >&2
}
trap cleanup EXIT
PUBLIC="$(ssh phongbk "rm -f $KEY $KEY.pub && ssh-keygen -q -t ed25519 -N '' -C gemma-upload -f $KEY && cat $KEY.pub")"
vm "umask 077; sed -i '/ gemma-upload\$/d' ~/.ssh/authorized_keys 2>/dev/null || true
echo 'restrict,command=\"rrsync -wo $TARGET\" $PUBLIC' >> ~/.ssh/authorized_keys"
ssh phongbk "rsync -rt --partial --info=progress2 \
    -e 'ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KEY.hosts -o ServerAliveInterval=30' \
    $SOURCE/ aniket@$IP:"

echo "== checksums"
SUMS="cd DIR && sha256sum \$(ls) | LC_ALL=C sort -k2"
sent="$(ssh phongbk "${SUMS/DIR/$SOURCE}")"
got="$(vm "${SUMS/DIR/$TARGET}")"
[ "$sent" = "$got" ] || { echo "the copy differs; run this again" >&2; diff <(echo "$sent") <(echo "$got") >&2; exit 1; }

echo "== vLLM patch and gateway"
gcloud compute scp "$HERE/vllm_t4_patch.py" "$HERE/gateway_two_models.py" "aniket@${VM[0]}:/tmp/" "${VM[@]:1}" --quiet
vm "set -e
$VENV/bin/python /tmp/vllm_t4_patch.py \$(echo $VENV/lib/python3*/site-packages/vllm)
$VENV/bin/python /tmp/gateway_two_models.py $GATEWAY"

echo "READY: the app starts Gemma on its next scan. The VM stays on, and billed, until stopped:"
echo "  gcloud compute instances stop ${VM[*]}"
