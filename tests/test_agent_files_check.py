"""Tests for tools/check_agent_files.py, the pre-commit and CI check on agent instructions and skills.

Run from the repository root:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK = REPO_ROOT / "tools" / "check_agent_files.py"


class AgentFilesCheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel_path: str, text: str) -> Path:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def add_valid_pair(self, folder: str = "", lines: int = 5) -> None:
        prefix = f"{folder}/" if folder else ""
        body = "\n".join(f"Line {i}" for i in range(lines)) + "\n"
        self.write(f"{prefix}AGENTS.md", body)
        self.write(f"{prefix}CLAUDE.md", "@AGENTS.md\n")

    def add_valid_skill(self, name: str = "demo-skill", body_lines: int = 10) -> None:
        body = "\n".join(f"Detail {i}" for i in range(body_lines))
        text = f'---\nname: {name}\ndescription: "Does a useful check: end to end."\n---\n\n{body}\n'
        self.write(f".agents/skills/{name}/SKILL.md", text)
        claude_dir = self.root / ".claude" / "skills"
        claude_dir.mkdir(parents=True, exist_ok=True)
        os.symlink(f"../../.agents/skills/{name}", claude_dir / name)

    def run_check(self, root: Path | None = None) -> subprocess.CompletedProcess[str]:
        target = root or self.root
        return subprocess.run(
            [sys.executable, str(CHECK), "--root", str(target)],
            capture_output=True,
            text=True,
        )

    def test_current_repository_passes(self):
        result = self.run_check(REPO_ROOT)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_nonexistent_or_empty_root_fails(self):
        missing = self.run_check(self.root / "does-not-exist")
        self.assertEqual(missing.returncode, 1)
        self.assertIn("does not exist", missing.stdout)

        empty = self.run_check()
        self.assertEqual(empty.returncode, 1)
        self.assertIn("no AGENTS.md", empty.stdout)

    def test_valid_pairs_and_symlinked_skill_pass(self):
        self.add_valid_pair()
        self.add_valid_pair("blog")
        self.add_valid_skill("demo-skill")
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("2 AGENTS.md/CLAUDE.md pairs", result.stdout)
        self.assertIn("1 symlinked skills", result.stdout)

    def test_missing_claude_stub_fails(self):
        self.write("code/AGENTS.md", "# Rules\n")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("code/AGENTS.md", result.stdout)
        self.assertIn("missing sibling code/CLAUDE.md", result.stdout)

    def test_orphan_claude_md_fails(self):
        self.write("blog/CLAUDE.md", "# Rules only in CLAUDE.md\n")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("blog/CLAUDE.md", result.stdout)
        self.assertIn("orphan CLAUDE.md", result.stdout)

    def test_duplicated_claude_md_fails(self):
        self.write("logo/AGENTS.md", "# Rules\n")
        self.write("logo/CLAUDE.md", "# Rules\n")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("logo/CLAUDE.md", result.stdout)
        self.assertIn("@AGENTS.md", result.stdout)

    def test_agents_md_line_budget_boundary(self):
        self.add_valid_pair(lines=199)
        self.assertEqual(self.run_check().returncode, 0)

        self.add_valid_pair(lines=200)
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("AGENTS.md", result.stdout)
        self.assertIn("200 lines", result.stdout)

    def test_skill_missing_claude_symlink_fails(self):
        self.write(
            ".agents/skills/demo/SKILL.md",
            '---\nname: demo\ndescription: "Valid description"\n---\nBody\n',
        )
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn(".claude/skills/demo", result.stdout)
        self.assertIn("missing Claude symlink", result.stdout)

    def test_skill_wrong_symlink_target_and_dangling_symlink_fail(self):
        self.add_valid_skill("demo")
        link = self.root / ".claude/skills/demo"
        link.unlink()
        os.symlink("../.agents/skills/demo", link)
        wrong = self.run_check()
        self.assertEqual(wrong.returncode, 1)
        self.assertIn("symlink points to", wrong.stdout)

        link.unlink()
        os.symlink("../../.agents/skills/demo", link)
        os.symlink("../../.agents/skills/gone", self.root / ".claude/skills/gone")
        dangling = self.run_check()
        self.assertEqual(dangling.returncode, 1)
        self.assertIn("dangling or unbacked symlink", dangling.stdout)

    def test_canonical_skill_as_symlink_fails(self):
        real = self.root / "elsewhere"
        real.mkdir()
        (self.root / ".agents/skills").mkdir(parents=True)
        os.symlink(str(real), self.root / ".agents/skills/linked")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("must be a real directory, not a symlink", result.stdout)

    def test_skill_real_copy_in_claude_dir_fails(self):
        self.write(
            ".agents/skills/demo/SKILL.md",
            '---\nname: demo\ndescription: "Valid description"\n---\nBody\n',
        )
        self.write(
            ".claude/skills/demo/SKILL.md",
            '---\nname: demo\ndescription: "Copied"\n---\nBody\n',
        )
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn(".claude/skills/demo", result.stdout)
        self.assertIn("not a real copy", result.stdout)

    def test_stray_dir_in_claude_skills_fails(self):
        self.write(".claude/skills/only-claude/SKILL.md", "---\nname: only-claude\ndescription: x\n---\n")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn(".claude/skills/only-claude", result.stdout)
        self.assertIn("real directory", result.stdout)

    def test_skill_frontmatter_validation_errors(self):
        self.add_valid_skill("demo-skill")

        # Missing SKILL.md
        (self.root / ".agents/skills/demo-skill/SKILL.md").unlink()
        missing_md = self.run_check()
        self.assertEqual(missing_md.returncode, 1)
        self.assertIn("missing SKILL.md", missing_md.stdout)

        # Missing frontmatter
        self.write(".agents/skills/demo-skill/SKILL.md", "# No frontmatter\n")
        missing_fm = self.run_check()
        self.assertEqual(missing_fm.returncode, 1)
        self.assertIn("missing YAML frontmatter", missing_fm.stdout)

        # Unclosed frontmatter
        self.write(".agents/skills/demo-skill/SKILL.md", "---\nname: demo-skill\n")
        unclosed = self.run_check()
        self.assertEqual(unclosed.returncode, 1)
        self.assertIn("unclosed YAML frontmatter", unclosed.stdout)

        # Name mismatch (with valid YAML)
        self.write(
            ".agents/skills/demo-skill/SKILL.md",
            '---\nname: wrong-name\ndescription: "Valid description"\n---\nBody\n',
        )
        mismatch = self.run_check()
        self.assertEqual(mismatch.returncode, 1)
        self.assertIn("must match directory name", mismatch.stdout)

        # Empty description
        self.write(
            ".agents/skills/demo-skill/SKILL.md",
            '---\nname: demo-skill\ndescription: ""\n---\nBody\n',
        )
        empty_desc = self.run_check()
        self.assertEqual(empty_desc.returncode, 1)
        self.assertIn("non-empty string", empty_desc.stdout)

        # Unquoted colon breaks YAML
        self.write(
            ".agents/skills/demo-skill/SKILL.md",
            "---\nname: demo-skill\ndescription: unquoted: colon breaks yaml\n---\nBody\n",
        )
        bad_yaml = self.run_check()
        self.assertEqual(bad_yaml.returncode, 1)
        self.assertIn("demo-skill/SKILL.md", bad_yaml.stdout)

    def test_skill_line_budget_boundary(self):
        # 5 header lines + 494 body lines = 499 lines -> pass
        self.add_valid_skill("edge-skill", body_lines=494)
        self.assertEqual(self.run_check().returncode, 0)

        # 5 header lines + 495 body lines = 500 lines -> fail
        self.write(
            ".agents/skills/edge-skill/SKILL.md",
            '---\nname: edge-skill\ndescription: "Valid"\n---\n\n' + "\n".join(f"L{i}" for i in range(495)) + "\n",
        )
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("must be < 500", result.stdout)

    def test_nested_agents_md_links_resolve_strictly_from_doc_dir(self):
        self.write("code/docs/guide.md", "# Guide\n")
        self.write("blog/AGENTS.md", "Broken relative [guide](code/docs/guide.md).\n")
        self.write("blog/CLAUDE.md", "@AGENTS.md\n")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("blog/AGENTS.md:1", result.stdout)
        self.assertIn("code/docs/guide.md", result.stdout)

        # Explicit mirrored notes/AGENTS.md exception allows repo-root-relative links.
        self.add_valid_skill("recall")
        self.write("blog/AGENTS.md", "Valid relative [guide](../code/docs/guide.md).\n")
        self.write("notes/AGENTS.md", "Apply [recall](.agents/skills/recall/SKILL.md).\n")
        self.write("notes/CLAUDE.md", "@AGENTS.md\n")
        self.assertEqual(self.run_check().returncode, 0)

    def test_broken_repo_path_and_absolute_link_fail(self):
        self.write("AGENTS.md", "Run `code/scripts/does_not_exist.py` or see [abs](/Users/someone/file.md).\n")
        self.write("CLAUDE.md", "@AGENTS.md\n")
        result = self.run_check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("code/scripts/does_not_exist.py", result.stdout)
        self.assertIn("absolute Markdown link", result.stdout)

    def test_valid_links_line_suffixes_schemes_and_fences_pass(self):
        self.write("code/docs/my guide.md", "# Guide\n")
        self.write("code/scripts/run.py", "print('ok')\n")
        self.write(
            "AGENTS.md",
            "\n".join(
                [
                    'Read [guide](code/docs/my%20guide.md "My title") and `code/scripts/run.py:1` and `code/scripts/run.py::test_a`.',
                    "Ignore `report.json`, [obsidian](obsidian://open?vault=x), and inline example `[bad](no/such/file.md)`.",
                    "~~~~md",
                    "[inside fence](still/not/checked.md) and `code/fake.py`",
                    "```",
                    "still inside 4-tilde fence [nope](nope.md)",
                    "~~~~",
                    "",
                ]
            ),
        )
        self.write("CLAUDE.md", "@AGENTS.md\n")
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == "__main__":
    unittest.main()
