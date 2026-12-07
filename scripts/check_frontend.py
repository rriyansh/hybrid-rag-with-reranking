"""Check the browser scripts embedded in the Workbench HTML with Node."""
from html.parser import HTMLParser
from pathlib import Path
import subprocess


class BrowserScripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inline = False
        self.scripts = []

    def handle_starttag(self, tag, attrs):
        if tag != "script":
            return
        attributes = dict(attrs)
        self.inline = "src" not in attributes and attributes.get("type", "") in (
            "", "text/javascript", "application/javascript",
        )
        if self.inline:
            self.scripts.append("")

    def handle_data(self, data):
        if self.inline:
            self.scripts[-1] += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.inline = False


def main():
    frontend = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
    parser = BrowserScripts()
    parser.feed(frontend.read_text(encoding="utf-8"))
    parser.close()
    if not any(script.strip() for script in parser.scripts):
        raise SystemExit("No inline Workbench JavaScript found.")
    for script in parser.scripts:
        subprocess.run(["node", "--check", "-"], input=script, text=True, check=True)
    print(f"Checked {len(parser.scripts)} inline browser script(s).")


if __name__ == "__main__":
    main()
