"""QTracX POC access controller for the administrator's Google Cloud SDK computer.

  python qtracx_poc.py open     Publish TCP 8080 for this boot and check for HTTP 401
  python qtracx_poc.py status   Inspect the VM and the POC firewall configuration
  python qtracx_poc.py close    Remove the POC firewall rule, tag and runtime override

Requirements: Python 3.9+ standard library and your configured gcloud CLI.
No passwords, API keys or model files are copied. The external test sends no key.
This is plain HTTP from any IPv4 address. Use a disposable key and synthetic data
only. Close after the demo. Google Cloud retains firewall rules across VM stops.
"""
import http.client
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import time

PROJECT = "qtracx"
ZONE = "asia-south1-b"
VM = "qwen-gdt-t4"
LOGIN = "aniket"
SERVICE = "qtracx-gateway.service"
DROP_DIR = "/run/systemd/system/" + SERVICE + ".d"
DROP = DROP_DIR + "/91-qtracx-demo.conf"
GATE = "/home/aniket/qwen-service/"
GCLOUD = shutil.which("gcloud.cmd" if os.name == "nt" else "gcloud")
ZONE_ARG = "--zone=" + ZONE
LABEL = "qtracx-poc-http-8080"
PUBLIC = "0.0.0.0/0"


class Problem(Exception):
    pass


def cli(*args, as_json=False):
    cmd = [GCLOUD, "compute", *args, "--project=" + PROJECT]
    if as_json:
        cmd.append("--format=json")
    # All commands use fixed parameters or strictly validated GCE identifiers.
    proc = subprocess.run(cmd, stdout=subprocess.PIPE)
    if proc.returncode != 0:
        raise Problem("gcloud failed on " + " ".join(args[:2]) + ". See the error above.")
    output = proc.stdout.decode("utf-8-sig", errors="replace").strip()
    return json.loads(output) if as_json else output


def vm_info():
    data = cli("instances", "describe", VM, ZONE_ARG, as_json=True)
    if not re.fullmatch(r"[0-9]{1,20}", str(data.get("id", ""))):
        raise Problem("Missing Compute Engine instance ID.")
    return data


def vm_tag(info):
    return "qtracx-http-" + str(info["id"])


def network(info):
    interfaces = info["networkInterfaces"]
    if len(interfaces) != 1:
        raise Problem("Expected one NIC. No changes made.")
    link = interfaces[0]["network"]
    match = re.search(r"/projects/qtracx/global/networks/([a-z][a-z0-9-]{0,62})$", link)
    if not match:
        raise Problem("Expected a VPC in project qtracx. Check the network before continuing.")
    return match.group(1)


def current_ip(info):
    if info.get("status") != "RUNNING":
        raise Problem("The VM is not running. Start the existing VM first.")
    for cfg in info["networkInterfaces"][0].get("accessConfigs", []):
        if cfg.get("natIP"):
            ip = ipaddress.IPv4Address(cfg["natIP"])
            if ip.is_global:
                return str(ip)
    raise Problem("No external IPv4 address is attached. No address was reserved.")


def tags(info):
    return (info.get("tags") or {}).get("items") or []


def owned_rule(info):
    name = vm_tag(info)
    rows = cli("firewall-rules", "list", "--filter=name=" + name, as_json=True)
    if not rows:
        return False
    rule = rows[0]
    valid = (len(rows) == 1 and rule["name"] == name and rule.get("description") == LABEL
             and rule.get("direction") == "INGRESS"
             and rule["network"].endswith("/projects/" + PROJECT + "/global/networks/" + network(info))
             and rule.get("targetTags") == [name] and rule.get("sourceRanges") == [PUBLIC]
             and not rule.get("sourceTags") and not rule.get("sourceServiceAccounts")
             and rule.get("allowed") == [{"IPProtocol": "tcp", "ports": ["8080"]}])
    if not valid:
        raise Problem("A different firewall rule uses the demo name. Leaving it unchanged.")
    return True


def check_scope(info):
    # Do not attach an existing tag used by some other VM or another VPC rule.
    name = vm_tag(info)
    vms = cli("instances", "list", "--format=json(id,tags)")
    for other in json.loads(vms):
        if str(other.get("id")) != str(info["id"]) and name in tags(other):
            raise Problem("Another VM uses the demo tag. Stopping.")
    rules = cli("firewall-rules", "list", "--format=json(name,targetTags,sourceTags)")
    for rule in json.loads(rules):
        if rule["name"] != name and name in ((rule.get("targetTags") or []) + (rule.get("sourceTags") or [])):
            raise Problem("Another rule uses the demo tag. Stopping.")


def ssh(script):
    return cli("ssh", LOGIN + "@" + VM, ZONE_ARG, "--command=" + script)


def listen(enable):
    # /run is cleared at reboot. Never edit the model unit or its port.
    if enable:
        action = (
            f"sudo -n mkdir -p {DROP_DIR}; "
            "printf '[Service]\\nEnvironment=QTRACX_GATEWAY_BIND=0.0.0.0\\n' "
            f"| sudo -n tee {DROP} >/dev/null; "
        )
    else:
        action = f"if [ ! -e {DROP} ]; then exit 0; fi; sudo -n rm -f {DROP}; "
    commands = ("set -e; " + action +
                f"sudo -n systemctl daemon-reload; sudo -n systemctl restart {SERVICE}; ")
    if enable:
        commands += ("sleep 3; " + GATE + ".venv/bin/python " + GATE +
                     "qtracx_gateway.py check; ss -H -ltn")
    reply = ssh(commands)
    if enable:
        bindings = {line.split()[3] for line in reply.splitlines()
                    if line.lstrip().startswith("LISTEN") and len(line.split()) >= 4}
        gateway = {addr for addr in bindings if addr.endswith(":8080")}
        model = {addr for addr in bindings if addr.endswith(":8001")}
        if ("GATEWAY_CHECK_PASSED" not in reply or gateway != {"0.0.0.0:8080"}
                or model != {"127.0.0.1:8001"}):
            raise Problem("The gateway checks or listener addresses were unexpected.")
        print("VM checks passed. The model remains on 127.0.0.1:8001.", flush=True)


def check_public(ip):
    # No redirects, proxy, API key, or client data.
    for _ in range(6):
        conn = http.client.HTTPConnection(ip, 8080, timeout=4)
        try:
            conn.request("GET", "/health")
            response = conn.getresponse()
            reply = response.read(2048)
            if (response.status != 401 or response.getheader("WWW-Authenticate") != "Bearer"
                    or json.loads(reply).get("detail") != "Valid API key required."):
                raise Problem(f"Unexpected external response (HTTP {response.status}).")
            return
        except (OSError, http.client.HTTPException):
            time.sleep(1)
        finally:
            conn.close()
    raise Problem("Could not reach TCP 8080 from this PC. Check VPC, host and office network policies.")


def remove_rule(name):
    cli("firewall-rules", "delete", name, "--quiet")


def remove_tag(name):
    cli("instances", "remove-tags", VM, ZONE_ARG, "--tags=" + name)


def open_demo(info):
    ip, vpc, name = current_ip(info), network(info), vm_tag(info)
    exists = owned_rule(info)
    check_scope(info)
    already_tagged = name in tags(info)
    print(f"POC for {VM}. Public IPv4 HTTP on port 8080. Synthetic data only.", flush=True)
    print("Checking the gateway and running a test image on the VM...", flush=True)
    undo = []
    success = False
    try:
        undo.append(("turn off the public listener", lambda: listen(False)))
        listen(True)
        if not exists:
            cli("firewall-rules", "create", name, "--direction=INGRESS", "--network=" + vpc,
                "--allow=tcp:8080", "--source-ranges=" + PUBLIC, "--target-tags=" + name,
                "--description=" + LABEL)
            undo.append(("delete the demo rule", lambda: remove_rule(name)))
        if not already_tagged:
            cli("instances", "add-tags", VM, ZONE_ARG, "--tags=" + name)
            undo.append(("remove the demo tag", lambda: remove_tag(name)))
        newest = vm_info()
        if vm_tag(newest) != name or current_ip(newest) != ip or name not in tags(newest):
            raise Problem("VM identity, address or tag changed during setup.")
        if not owned_rule(newest):
            raise Problem("The scoped rule was not found after creation.")
        check_public(ip)
        success = True
        print("External health check without a key: HTTP 401 (expected)")
        print("POC_ACCESS_READY")
        print(f"API base URL: http://{ip}:8080/v1")
        print("Models: qwen-gdt or gemma-gdt, whichever is loaded")
        print("Close with: python qtracx_poc.py close")
    finally:
        if not success:
            print("Setup incomplete. Reverting this run's changes.", file=sys.stderr)
            for label, fn in reversed(undo):
                try:
                    fn()
                except Exception:
                    print("Could not " + label + ". Run the close command.", file=sys.stderr)


def close_demo(info):
    name = vm_tag(info)
    errors = []
    actions = [("remove the demo rule", lambda: remove_rule(name) if owned_rule(info) else None)]
    if name in tags(info):
        actions.append(("remove the tag", lambda: remove_tag(name)))
    if info.get("status") == "RUNNING":
        actions.append(("restore local-only mode", lambda: listen(False)))
    for label, fn in actions:
        try:
            fn()
        except Exception as exc:
            errors.append(label + " (" + str(exc) + ")")
    if errors:
        raise Problem("Check cleanup: " + ", ".join(errors))
    print("POC_ACCESS_CLOSED. Model and local gateway retained.")


def main():
    if not GCLOUD:
        raise Problem("Run this in the Google Cloud SDK terminal with gcloud on PATH.")
    if len(sys.argv) != 2 or sys.argv[1] not in ("open", "close", "status"):
        raise Problem("Run python qtracx_poc.py open, close or status.")
    info = vm_info()
    if sys.argv[1] == "open":
        open_demo(info)
    elif sys.argv[1] == "close":
        close_demo(info)
    else:
        print("VM state:", info.get("status"))
        print("Firewall rule present:", owned_rule(info))
        print("Tag on this VM:", vm_tag(info) in tags(info))
        if info.get("status") == "RUNNING":
            print("Current external IP:", current_ip(info))
            print(ssh("ss -H -ltn 'sport = :8080'"))


if __name__ == "__main__":
    try:
        main()
    except (OSError, Problem, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        sys.exit("Stopped: " + str(exc))
