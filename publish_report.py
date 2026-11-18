from pathlib import Path
import argparse
import json
import os
import re


def publish_report(report_path, repo, branch):
    import base64, urllib.request, urllib.error
    from urllib.parse import quote
    if not re.fullmatch(r"[\w.-]+/[\w.-]+",repo):
        raise ValueError("Заполните repo в конфигурации")
    token = os.environ["GITHUB_TOKEN"]
    report = json.loads(report_path.read_bytes())
    name = f"{report['experiment']}-{report['run']}.json"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("Invalid report filename")
    url = f"https://api.github.com/repos/{repo}/contents/reports/{name}"
    headers = {"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","Content-Type":"application/json"}
    content = base64.b64encode(report_path.read_bytes()).decode()
    payload = dict(message=f"Report {name}",branch=branch,content=content)
    request = urllib.request.Request(url,data=json.dumps(payload).encode(),headers=headers,method="PUT")
    try:
        with urllib.request.urlopen(request,timeout=45) as response:
            print(json.load(response)["content"]["html_url"])
    except urllib.error.HTTPError as error:
        if error.code in (409,422):
            check = urllib.request.Request(url+"?ref="+quote(branch,safe=""),headers=headers)
            with urllib.request.urlopen(check,timeout=30) as response:
                remote = json.load(response)
            if base64.b64decode(remote["content"]) == report_path.read_bytes():
                print(remote["html_url"])
                return
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("repo")
    parser.add_argument("branch")
    args = parser.parse_args()
    publish_report(args.report, args.repo, args.branch)

