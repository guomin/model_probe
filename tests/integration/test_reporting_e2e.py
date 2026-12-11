"""报告生成端到端测试：真实分析产物形状的数据 → HTML 报告落盘。

数据 schema 严格对齐 _prepare_overview_data 的读取路径
（model / probe_results.layer_accuracies / probe_results.knowledge_types /
probe_results.{task}_by_layer / attention_results.head_patterns）。
"""

import pytest

pytestmark = pytest.mark.integration


@pytest.fixture
def analysis_results():
    """符合报告 schema 的最小分析结果（键名与 generator 的读取路径一一对应）。"""
    return {
        "model": {
            "name": "gpt2",
            "num_layers": 12,
            "hidden_dim": 768,
            "num_parameters": "124M",
        },
        "probe_results": {
            "layer_accuracies": {
                str(layer): round(0.45 + 0.04 * layer, 3) for layer in range(12)
            },
            "knowledge_types": {"事实型": 0.62, "常识型": 0.38},
            "syntax_by_layer": [round(0.5 + 0.03 * i, 3) for i in range(12)],
            "semantic_by_layer": [round(0.4 + 0.045 * i, 3) for i in range(12)],
        },
        "attention_results": {
            "head_patterns": ["positional", "induction", "inhibition"],
        },
    }


class TestReportGeneration:
    """ReportGenerator 端到端。"""

    def test_generate_overview_writes_html(self, analysis_results, tmp_path):
        from model_probe.reporting import ReportGenerator

        generator = ReportGenerator()
        output_path = tmp_path / "overview.html"

        html = generator.generate_overview(
            analysis_results, str(output_path), title="集成测试报告"
        )

        assert output_path.exists()
        content = output_path.read_text(encoding="utf-8")
        assert len(content) > 500  # 渲染出的页面应有实质内容
        assert content == html
        assert "集成测试报告" in content

    def test_generate_full_report(self, analysis_results, tmp_path):
        """generate_full_report 目前只实现 overview 页（源码中其余页面为 TODO）。"""
        from model_probe.reporting import ReportGenerator

        generator = ReportGenerator()
        report_dir = tmp_path / "report"

        main_page = generator.generate_full_report(analysis_results, str(report_dir))

        assert main_page is not None
        index_html = report_dir / "index.html"
        assert index_html.exists()
        assert index_html.read_text(encoding="utf-8").strip() != ""

    def test_findings_extracted_from_results(self, analysis_results):
        """真实数据应触发关键发现提取逻辑。"""
        from model_probe.reporting import ReportGenerator

        generator = ReportGenerator()
        data = generator._prepare_overview_data(analysis_results)

        assert data["model"] == analysis_results["model"]
        # layer_accuracies → 最优层发现；knowledge_types → 知识类型发现；
        # head_patterns → 注意力模式发现
        titles = [f["title"] for f in data["findings"]]
        assert len(data["findings"]) == 3
        assert any("层" in t for t in titles)
        assert any("知识" in t for t in titles)
        assert data["layer_tasks"], "syntax/semantic_by_layer 应生成层任务数据"

    def test_empty_results_still_renders(self, tmp_path):
        """空 results 走默认值分支，报告仍应生成（鲁棒性路径）。"""
        from model_probe.reporting import ReportGenerator

        generator = ReportGenerator()
        output_path = tmp_path / "empty.html"

        generator.generate_overview({}, str(output_path))
        assert output_path.exists()
        assert output_path.read_text(encoding="utf-8").strip() != ""


class TestQuickReport:
    """QuickReportGenerator 快速 Markdown 报告。"""

    def test_quick_report_generation(self, tmp_path):
        from model_probe.reporting import QuickReportGenerator

        generator = QuickReportGenerator()
        results = {
            "num_layers": 12,
            "num_params": "124M",
            "hidden_dim": 768,
            "layers": [{"index": 0, "accuracy": 0.52}, {"index": 1, "accuracy": 0.61}],
        }
        output_path = tmp_path / "quick_report.md"

        content = generator.generate(results, str(output_path), title="快速报告")

        assert output_path.exists()
        assert content == output_path.read_text(encoding="utf-8")
        assert "快速报告" in content
        assert "第0层" in content  # 各层表现逐行渲染
