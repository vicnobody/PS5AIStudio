#!/usr/bin/env python3
"""
Exchanges a Sony Remote Play OAuth redirect URL (from QR code login)
for the Base64-encoded PSN Account-ID required by chiaki-ng.
"""
import base64
import json
import struct
import sys
import urllib.parse
import urllib.request

CLIENT_ID = "ba495a24-818c-472b-b12d-ff231c1b5745"
CLIENT_SECRET = "mvaiZkRsAsI1IBkY"
REDIRECT_URI = "https://remoteplay.dl.playstation.net/remoteplay/redirect"
SCOPE = (
    "psn:clientapp "
    "referenceDataService:countryConfig.read "
    "pushNotification:webSocket.desktop.connect "
    "sessionManager:remotePlaySession.system.update"
)

LOGIN_URL = (
    "https://auth.api.sonyentertainmentnetwork.com/2.0/oauth/authorize?"
    + urllib.parse.urlencode(
        {
            "service_entity": "urn:service-entity:psn",
            "response_type": "code",
            "client_id": CLIENT_ID,
            "redirect_uri": REDIRECT_URI,
            "scope": SCOPE,
            "request_locale": "en_US",
            "ui": "pr",
            "service_logo": "ps",
            "layout_type": "popup",
            "smcid": "remoteplay",
            "prompt": "always",
            "PlatformPrivacyWs1": "minimal",
        }
    )
)


def exchange_redirect_url(redirect_url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(redirect_url.strip())
    params = urllib.parse.parse_qs(parsed.query)
    code_list = params.get("code")
    if not code_list:
        raise ValueError("URL 中找不到 code= 參數，請確認複製的是完整的 redirect?code=... 網址。")
    code = code_list[0]

    basic = base64.b64encode(f"{CLIENT_ID}:{CLIENT_SECRET}".encode()).decode()
    body = urllib.parse.urlencode(
        {
            "grant_type": "authorization_code",
            "code": code,
            "scope": SCOPE,
            "redirect_uri": REDIRECT_URI,
        }
    ).encode()

    req = urllib.request.Request(
        "https://auth.api.sonyentertainmentnetwork.com/2.0/oauth/token",
        data=body,
        headers={
            "Authorization": f"Basic {basic}",
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "RemotePlay/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        token_data = json.loads(resp.read().decode())

    access_token = token_data["access_token"]

    # Official chiaki psn-account-id.py endpoint: returns JSON with "user_id"
    info_req = urllib.request.Request(
        f"https://auth.api.sonyentertainmentnetwork.com/2.0/oauth/token/{access_token}",
        headers={
            "Authorization": f"Basic {basic}",
            "User-Agent": "RemotePlay/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(info_req, timeout=15) as resp:
            info_data = json.loads(resp.read().decode())
        user_id_str = str(info_data["user_id"])
    except Exception:
        profile_req = urllib.request.Request(
            "https://us-prof.np.community.playstation.net/userProfile/v1/users/me/profile2?fields=accountId",
            headers={
                "Authorization": f"Bearer {access_token}",
                "User-Agent": "RemotePlay/1.0",
            },
        )
        with urllib.request.urlopen(profile_req, timeout=15) as resp:
            profile_data = json.loads(resp.read().decode())
        user_id_str = str(profile_data["profile"]["accountId"])

    account_id_bytes = struct.pack("<Q", int(user_id_str))
    encoded_b64 = base64.b64encode(account_id_bytes).decode()
    return user_id_str, encoded_b64


def main() -> None:
    if len(sys.argv) < 2:
        print("請開啟以下連結並用 PlayStation App 掃 QR Code 登入：")
        print(LOGIN_URL)
        print("\n登入後把瀏覽器網址列的 redirect?code=... 網址作為參數傳入本腳本即可。")
        return

    user_id, encoded = exchange_redirect_url(sys.argv[1])
    print(f"Numeric Account ID: {user_id}")
    print(f"Chiaki Base64 Account-ID: {encoded}")


if __name__ == "__main__":
    main()
