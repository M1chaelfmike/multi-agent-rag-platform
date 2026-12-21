import socket
import ssl
from ipaddress import ip_network
from unittest.mock import patch

import httpx
import pytest

from app.services import provider_transport as net


HOST = "api.siliconflow.cn"


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setenv("CDP_PROVIDER_ALIDNS", "1")


@pytest.mark.parametrize("ip", ["8.8.8.8", "198.18.1.177", "198.19.1.1", "10.0.0.1", "100.100.100.200"])
def test_tls_cname_and_mixed_answers(ip):
    with patch.object(httpx, "Client") as client:
        get = client.return_value.__enter__.return_value.get
        get.return_value.json.return_value = {
            "TC": False, "Status": 0, "Question": {"name": HOST + ".", "type": 1},
            "Answer": [
                {"type": 1, "name": "unrelated.", "data": "9.9.9.9"},
                {"type": 5, "name": HOST + ".", "data": "alias."},
                {"type": 1, "name": "alias.", "data": "8.8.8.8"},
                {"type": 1, "name": "alias.", "data": ip},
            ],
        }
        if ip == "8.8.8.8":
            assert net.vetted_address(HOST, 443, None) == ip
        else:
            with pytest.raises(net.ConfigurationError, match="DNS_NOT_AUTHORIZED"):
                net.vetted_address(HOST, 443, None)
        assert client.call_args.kwargs["verify"].verify_mode == ssl.CERT_REQUIRED
        assert client.call_args.kwargs["trust_env"] is False
        assert get.call_args.kwargs["headers"]["Host"] == "dns.alidns.com"
        assert get.call_args.kwargs["extensions"]["sni_hostname"] == "dns.alidns.com"


def test_no_system_fallback():
    with patch.object(httpx, "Client") as client, patch.object(socket, "getaddrinfo") as system:
        get = client.return_value.__enter__.return_value.get
        get.side_effect = httpx.ConnectError("unreachable")
        with pytest.raises(net.ConfigurationError, match="DNS_FAILED"):
            net.vetted_address(HOST, 443, None)
        assert get.call_count == 2
        system.assert_not_called()


def test_split_and_disable(monkeypatch):
    for host in (HOST, "api.deepseek.com", "dashscope.aliyuncs.com", "ws.cn-beijing.maas.aliyuncs.com"):
        assert net.use_alidns(host, 443, None)
    for host in ("postgres", "api", HOST + ".invalid", "coding-plan.cn-beijing.maas.aliyuncs.com"):
        assert not net.use_alidns(host, 443, None)
    assert not net.use_alidns(HOST, 443, (ip_network("10.0.0.0/8"),))
    assert not net.use_alidns(HOST, 8443, None)
    monkeypatch.setenv("CDP_PROVIDER_ALIDNS", "0")
    with patch.object(socket, "getaddrinfo", return_value=[(socket.AF_INET, 0, 0, "", ("198.18.1.1", 443))]):
        with pytest.raises(net.ConfigurationError, match="DNS_NOT_AUTHORIZED"):
            net.vetted_address(HOST, 443, None)
