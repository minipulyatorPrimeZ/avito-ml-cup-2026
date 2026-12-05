"""Проверка перед коммитом: ищет в файлах, которые попадут в git, похожее на секреты.
Печатает только файл, строку и категорию — без самих значений. Код выхода 1, если что-то найдено.
Запуск: python check_secrets.py            (все файлы, которые git видит: отслеживаемые + новые не игнорируемые)"""
import re
import subprocess
import sys

PATTERNS = {
    "token": re.compile(r"(ghp_|gho_|github_pat_|hf_[A-Za-z0-9]{20}|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16}|xox[bp]-)"),
    "api_key_assign": re.compile(r"(?i)(api[_-]?key|secret|password|passwd|token)\s*[:=]\s*['\"][^'\"\s]{12,}['\"]"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "ipv4": re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"),
    "ssh_target": re.compile(r"ssh\s+(-\S+\s+)*\S+@\S+|ssh -p \d+"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(com|ru|org|net|io|ai)\b"),
}
ALLOW_IP = {"127.0.0.1", "0.0.0.0"}
ALLOW_EMAIL = {"noreply@anthropic.com"}

files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                       capture_output=True, text=True, encoding="utf-8", check=True).stdout.splitlines()
hits = 0
for f in files:
    if f == "check_secrets.py":
        continue  # сами шаблоны
    try:
        text = open(f, "r", encoding="utf-8", errors="replace").read()
    except OSError:
        continue
    for n, line in enumerate(text.splitlines(), 1):
        for cat, rx in PATTERNS.items():
            for m in rx.finditer(line):
                v = m.group(0)
                if cat == "ipv4" and (v in ALLOW_IP or v.startswith("0.") or re.fullmatch(r"\d\.\d+\.\d+\.\d+", v)):
                    continue  # версии и десятичные дроби вида 0.39.12.1
                if cat == "email" and v in ALLOW_EMAIL:
                    continue
                print(f"{f}:{n}: {cat}")
                hits += 1
print(f"файлов {len(files)}, находок {hits}")
sys.exit(1 if hits else 0)
