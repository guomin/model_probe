#!/usr/bin/env python3
"""Markdown终端渲染器"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rich.console import Console
from rich.markdown import Markdown
import os

def render_md(filepath):
    with open(filepath, 'r') as f:
        content = f.read()
    
    console = Console()
    md = Markdown(content)
    console.print(md)

if __name__ == "__main__":
    filepath = sys.argv[1] if len(sys.argv) > 1 else "analysis_report.md"
    render_md(filepath)
