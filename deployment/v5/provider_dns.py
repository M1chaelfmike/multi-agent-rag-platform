"""Compare Docker DNS with authorized provider resolution without making model requests."""
import socket
import sys
from ipaddress import ip_address

from app.services.provider_transport import (
    ConfigurationError, FAKE_IP, PROVIDERS, destination_policy, use_alidns, vetted_address,
)


def docker_result(host):
    try:
        answers = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return "FAILED"
    return "FAKE_IP" if any(ip_address(row[4][0]) in FAKE_IP for row in answers) else "OK"


def main():
    failed = False
    for provider in ("cloud", "deepseek", "dashscope"):
        (_, host, port), networks = destination_policy(provider, PROVIDERS[provider].endpoint)
        resolver = "AliDNS" if use_alidns(host, port, networks) else "system"
        result = "OK"
        try:
            vetted_address(host, port, networks)
        except ConfigurationError as exc:
            failed = True
            result = str(exc)
        print(host, "system=" + docker_result(host), resolver, result)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
