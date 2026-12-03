from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_PATH = BASE_DIR / "集成学习多样性实验报告.docx"

FONT_CN = "Microsoft YaHei"
FONT_EN = "Times New Roman"
TEXT = RGBColor(31, 41, 55)
MUTED = RGBColor(95, 105, 115)
ACCENT = "1F4E79"
PALE_BLUE = "EAF2F8"
WHITE = "FFFFFF"
BORDER = "D9D9D9"


def set_run_font(run, cn_font=FONT_CN, size=None, bold=None, color=None):
    run.font.name = cn_font
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), FONT_EN)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), FONT_EN)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), cn_font)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=100, bottom=80, end=100):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in [("top", top), ("start", start), ("bottom", bottom), ("end", end)]:
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color=BORDER, size=6):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        tag = f"w:{edge}"
        node = borders.find(qn(tag))
        if node is None:
            node = OxmlElement(tag)
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), str(size))
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), color)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def prevent_row_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def set_column_widths(table, widths):
    for row in table.rows:
        for index, width in enumerate(widths):
            row.cells[index].width = width


def style_paragraph(paragraph, size=10.5, bold=False, color=TEXT, align=None):
    if align is not None:
        paragraph.alignment = align
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.25
    for run in paragraph.runs:
        set_run_font(run, size=size, bold=bold, color=color)


def add_body(doc, text, bold_lead=None):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.3
    paragraph.paragraph_format.first_line_indent = Inches(0.22)
    if bold_lead and text.startswith(bold_lead):
        lead = paragraph.add_run(bold_lead)
        set_run_font(lead, size=10.5, bold=True, color=TEXT)
        body = paragraph.add_run(text[len(bold_lead):])
        set_run_font(body, size=10.5, color=TEXT)
    else:
        run = paragraph.add_run(text)
        set_run_font(run, size=10.5, color=TEXT)
    return paragraph


def add_heading(doc, text, level=1):
    paragraph = doc.add_paragraph()
    paragraph.style = doc.styles[f"Heading {level}"]
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(text)
    size = 15 if level == 1 else 11.5
    set_run_font(run, size=size, bold=True, color=RGBColor(0, 0, 0))
    for attribute in ["keep_together", "widow_control"]:
        setattr(paragraph.paragraph_format, attribute, True)
    return paragraph


def add_caption(doc, text, before=False):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(3 if before else 8)
    paragraph.paragraph_format.keep_with_next = before
    run = paragraph.add_run(text)
    set_run_font(run, size=9, color=MUTED)
    return paragraph


def add_figure(doc, image_path, caption, width):
    image_paragraph = doc.add_paragraph()
    image_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    image_paragraph.paragraph_format.keep_with_next = True
    image_paragraph.paragraph_format.space_before = Pt(4)
    image_paragraph.paragraph_format.space_after = Pt(0)
    run = image_paragraph.add_run()
    inline_shape = run.add_picture(str(image_path), width=width)
    doc_pr = inline_shape._inline.docPr
    doc_pr.set("descr", caption)
    doc_pr.set("title", caption)
    add_caption(doc, caption, before=False)


def add_table(doc, headers, rows, widths, caption, numeric_alignment="center"):
    add_caption(doc, caption, before=True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)

    header_row = table.rows[0]
    set_repeat_table_header(header_row)
    prevent_row_split(header_row)
    for index, header in enumerate(headers):
        cell = header_row.cells[index]
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_margins(cell)
        set_cell_shading(cell, ACCENT)
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(0)
        run = paragraph.add_run(header)
        set_run_font(run, size=8.7, bold=True, color=RGBColor(255, 255, 255))

    for row_index, values in enumerate(rows):
        row = table.add_row()
        prevent_row_split(row)
        for column_index, value in enumerate(values):
            cell = row.cells[column_index]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            if row_index % 2 == 0:
                set_cell_shading(cell, PALE_BLUE)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.05
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT
                if column_index == 0
                else getattr(WD_ALIGN_PARAGRAPH, numeric_alignment.upper())
            )
            run = paragraph.add_run(str(value))
            set_run_font(run, size=8.8, color=TEXT)

    set_column_widths(table, widths)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(1)
    return table


def add_page_number_footer(section):
    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    set_run_font(run, size=8.5, color=MUTED)
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_begin)
    run._r.append(instr_text)
    run._r.append(fld_char_end)


def configure_document(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.86)
    section.right_margin = Inches(0.86)
    section.header_distance = Inches(0.35)
    section.footer_distance = Inches(0.32)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_CN
    normal._element.rPr.rFonts.set(qn("w:ascii"), FONT_EN)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_EN)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = TEXT

    for style_name in ["Title", "Heading 1", "Heading 2"]:
        style = doc.styles[style_name]
        style.font.name = FONT_CN
        style._element.rPr.rFonts.set(qn("w:ascii"), FONT_EN)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_EN)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
        style.font.color.rgb = RGBColor(0, 0, 0)


def add_cover(doc, cv, holdout):
    for _ in range(3):
        doc.add_paragraph()

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(12)
    title_run = title.add_run("集成学习多样性对泰坦尼克号生存预测性能的影响")
    set_run_font(title_run, size=24, bold=True, color=RGBColor(0, 0, 0))

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(32)
    run = subtitle.add_run("实验报告")
    set_run_font(run, size=15, color=RGBColor(0, 0, 0))

    facts = [
        ("数据集", "泰坦尼克号乘客生存数据，891 条记录"),
        ("任务", "二分类，预测乘客是否生还"),
        ("模型", "CART 决策树及其多数投票集成"),
        ("验证", "重复分层交叉验证与固定留出集"),
        ("完成日期", "2026 年 12 月"),
    ]
    for label, value in facts:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(7)
        label_run = paragraph.add_run(f"{label}  ")
        set_run_font(label_run, size=10.5, bold=True, color=TEXT)
        value_run = paragraph.add_run(value)
        set_run_font(value_run, size=10.5, color=MUTED)

    doc.add_paragraph()
    lead = doc.add_paragraph()
    lead.alignment = WD_ALIGN_PARAGRAPH.CENTER
    lead.paragraph_format.space_before = Pt(20)
    lead.paragraph_format.space_after = Pt(4)
    run = lead.add_run("核心结果")
    set_run_font(run, size=10.5, bold=True, color=RGBColor(0, 0, 0))

    result = doc.add_paragraph()
    result.alignment = WD_ALIGN_PARAGRAPH.CENTER
    result.paragraph_format.left_indent = Inches(0.75)
    result.paragraph_format.right_indent = Inches(0.75)
    result.paragraph_format.space_after = Pt(0)
    run = result.add_run(
        "高多样性组交叉验证准确率 82.32%，比单树高 2.38 个百分点；"
        "低多样性组仅 79.97%，与单树基本持平。"
    )
    set_run_font(run, size=10.5, color=TEXT)

    doc.add_page_break()


def add_content(doc, cv, holdout):
    cv_lookup = cv.set_index("model")
    holdout_lookup = holdout.set_index("model")

    add_heading(doc, "1 实验目的与主要结论", 1)
    add_body(
        doc,
        "本实验比较单棵决策树、低多样性树投票和高多样性树投票在泰坦尼克号生存预测上的表现，"
        "检验模型之间的预测差异是否能够转化为集成性能。三组模型使用同一份数据、同一预处理流程和"
        "相同的测试划分。"
    )
    add_body(
        doc,
        "主要结论是：仅增加树的数量并不能改善预测。低多样性组的树间平均预测分歧率只有 1.63%，"
        "其准确率、F1 与单树几乎相同；加入自助采样和随机特征后，树间分歧率升至 18.38%，"
        "高多样性组在 50 个交叉验证折上的平均准确率达到 82.32%，F1 达到 0.7506，"
        "AUC 达到 0.8724。多样性使单棵树平均准确率降到 0.7781，但集成后的准确率反而达到 0.8232，"
        "说明成员误差之间的差异性可以带来聚合收益。"
    )
    add_body(
        doc,
        "这一结论有适用边界。固定留出集上高多样性组准确率更高，但 AUC 比单树低 0.0014；"
        "同时精确率上升、召回率下降。因此，多样性是本实验中提升多数投票准确率的重要因素，"
        "但能否提升所有指标仍取决于数据、阈值和评价目标。"
    )

    add_heading(doc, "2 数据集与预处理", 1)
    add_body(
        doc,
        "数据来自 seaborn 0.13.2 自带的 Titanic 数据副本，共 891 条记录，其中 342 人生还、"
        "549 人遇难，生还率为 38.38%。标签 survived 的取值 0 和 1 分别表示遇难与生还。"
        "原始字段包含年龄、性别、舱位、票价、登船港、家庭关系、船舱和身份类别等信息。"
    )
    add_body(
        doc,
        "建模使用 13 个输入特征。除原始字段外，构造家庭成员数、人均票价、是否独行和是否有船舱"
        "四个特征。alive 与预测目标重复，class、adult_male、embark_town 等字段又分别与现有字段"
        "重复，因此未纳入模型，避免信息冗余和目标泄漏。"
    )
    add_body(
        doc,
        "年龄有 177 个缺失值，采用训练折内中位数填补，并加入缺失指示变量；登船港有 2 个缺失值，"
        "保留为 Unknown；船舱有 688 个缺失值，也作为 Unknown 类别参与编码。"
        "类别字段采用独热编码，最终形成约 29 维输入。预处理放在每一折的训练部分内部完成，"
        "测试折只使用已拟合的参数，避免交叉验证泄漏。"
    )

    add_heading(doc, "3 模型与实验设计", 1)
    add_body(
        doc,
        "所有模型都以 CART 决策树为基学习器，设置 min_samples_leaf=3，不限制最大深度。"
        "单树使用全部训练数据和全部特征。低多样性组训练 25 棵树，每棵树仍使用全部训练数据和全部特征，"
        "只改变用于打破特征排序平局的随机种子。高多样性组同样训练 25 棵树，但每棵树先进行与原训练集"
        "同样大小的有放回自助采样，并在每次分裂时从约 29 个编码特征中随机抽取约平方根数量，即 5 至 6 个特征。"
    )

    group_rows = [
        ("单决策树", "全部训练样本", "全部特征", "不适用"),
        ("低多样性投票", "全部训练样本", "全部特征，仅改变随机种子", "约 1.63%"),
        ("高多样性投票", "自助采样", "每次分裂随机抽取约 5 至 6 个特征", "约 18.38%"),
    ]
    add_table(
        doc,
        ["实验组", "样本构造", "特征构造", "交叉验证树间分歧率"],
        group_rows,
        [Inches(1.25), Inches(1.55), Inches(2.45), Inches(1.45)],
        "表 1 三组实验的训练与多样性机制",
    )

    add_body(
        doc,
        "两次树投票均采用多数票。每棵树给出类别 0 或 1 的预测，票数较多的类别作为集成预测；"
        "若票数相同，则按类别编号取 0。为计算 AUC，集成分数取 25 棵树对类别 1 的预测概率平均值。"
        "准确率、F1、精确率和召回率均基于多数票结果计算。"
    )
    add_body(
        doc,
        "主评估采用 5 折重复 10 次的重复分层交叉验证，共得到 50 个折外测试结果。每个折都保持类别比例，"
        "三组模型共享完全相同的训练折和测试折。另用固定随机种子将数据按 75%/25% 分层划分，"
        "在独立留出集上绘制混淆矩阵、ROC 曲线并计算树间分歧率。所有过程固定随机种子 2026。"
    )

    add_heading(doc, "4 评价指标与多样性度量", 1)
    add_body(
        doc,
        "准确率衡量总体分类正确的比例，F1 以生还类为正类，综合精确率和召回率。AUC 衡量模型将生还者"
        "排在遇难者之前的能力，不受单一分类阈值影响。本文同时报告精确率和召回率，用于观察提高总体"
        "准确率是否牺牲了生还者识别。"
    )
    add_body(
        doc,
        "树间分歧率定义为所有树对在测试样本上预测不一致比例的均值。对 m 棵树中的每一对树，先计算"
        "二者预测不同的样本占比，再对所有树对取平均。该值越接近 0，说明树给出的错误和正确判断越相似；"
        "值越高，表示成员之间存在更多可用于投票互补的差异。"
    )

    add_heading(doc, "5 重复交叉验证结果", 1)
    main_rows = []
    for model in ["单决策树", "低多样性投票", "高多样性投票"]:
        row = cv_lookup.loc[model]
        main_rows.append(
            (
                model,
                f"{row.accuracy_mean:.3f} ± {row.accuracy_sd:.3f}",
                f"{row.precision_mean:.3f}",
                f"{row.recall_mean:.3f}",
                f"{row.f1_mean:.3f} ± {row.f1_sd:.3f}",
                f"{row.auc_mean:.3f} ± {row.auc_sd:.3f}",
                "-" if pd.isna(row.disagreement_mean) else f"{row.disagreement_mean:.3f}",
            )
        )
    add_table(
        doc,
        ["模型", "准确率", "精确率", "召回率", "F1", "AUC", "分歧率"],
        main_rows,
        [Inches(1.15), Inches(1.08), Inches(0.82), Inches(0.82), Inches(1.08), Inches(1.08), Inches(0.72)],
        "表 2 50 个重复交叉验证折上的均值与标准差",
    )

    add_figure(
        doc,
        OUTPUT_DIR / "fig1_cv_metric_distributions.png",
        "图 1 三组模型在 50 个交叉验证折上的指标分布",
        Inches(6.45),
    )

    add_body(
        doc,
        "低多样性组与单树的准确率差只有 0.02 个百分点，F1 反而低 0.04 个百分点，说明重复训练相近的树"
        "再加投票没有带来实际收益。该组的树间分歧主要来自少数特征排序平局，平均仅为 1.63%，"
        "且各折分布与单树高度重叠。"
    )
    add_body(
        doc,
        "高多样性组相对单树把准确率提高 2.38 个百分点，把 F1 提高 1.93 个百分点，把 AUC 提高 4.24 个百分点。"
        "其单棵树成员的平均准确率只有 77.81%，比单树低约 2.13 个百分点，但 25 棵树投票后的准确率"
        "达到 82.32%，比成员均值高 4.51 个百分点。这是本实验最直接的“弱成员、强集成”证据。"
    )
    add_body(
        doc,
        "高多样性组的精确率为 0.8200，明显高于单树的 0.7532；召回率则从 0.7129 降到 0.6959。"
        "多数投票仍能识别较多生还者，但随机特征和自助样本使模型在判定生还时更谨慎。"
        "因此，若业务目标更重视不漏掉生还者，仍需结合阈值调整或代价敏感学习。"
    )

    add_heading(doc, "6 固定留出集诊断", 1)
    holdout_rows = []
    for model in ["单决策树", "低多样性投票", "高多样性投票"]:
        row = holdout_lookup.loc[model]
        holdout_rows.append(
            (
                model,
                f"{row.accuracy:.3f}",
                f"{row.f1:.3f}",
                f"{row.auc:.3f}",
                f"{row.precision:.3f}",
                f"{row.recall:.3f}",
                f"{row.holdout_member_accuracy:.3f}",
            )
        )
    add_table(
        doc,
        ["模型", "准确率", "F1", "AUC", "精确率", "召回率", "成员平均准确率"],
        holdout_rows,
        [Inches(1.24), Inches(0.82), Inches(0.72), Inches(0.72), Inches(0.82), Inches(0.82), Inches(1.18)],
        "表 3 固定 25% 留出集上的结果",
    )

    add_figure(
        doc,
        OUTPUT_DIR / "fig2_holdout_confusion_matrices.png",
        "图 2 三组模型在固定留出集上的混淆矩阵",
        Inches(6.25),
    )
    add_body(
        doc,
        "固定留出集上，高多样性组准确率为 80.27%，比单树高 4.04 个百分点，F1 高 3.15 个百分点；"
        "它的成员平均准确率只有 75.82%，投票后同样出现明显增益。低多样性组的分歧率仅为 0.91%，"
        "三项主要指标与单树接近，再次说明模型数量本身没有形成有效互补。"
    )
    add_figure(
        doc,
        OUTPUT_DIR / "fig3_holdout_roc_curves.png",
        "图 3 固定留出集上的 ROC 曲线",
        Inches(5.15),
    )
    add_body(
        doc,
        "ROC 结果暴露出留出集抽样的影响。高多样性组准确率和 F1 更高，但 AUC 为 0.8219，"
        "略低于单树的 0.8233 和低多样性组的 0.8352。一个约 223 条样本的留出集不足以单独决定结论，"
        "因此本文将 50 折重复交叉验证作为主要证据，把留出集作为直观诊断，而不据单个 AUC 差值反向修改实验。"
    )
    add_figure(
        doc,
        OUTPUT_DIR / "fig4_holdout_tree_diversity.png",
        "图 4 固定留出集上两组集成成员的树间预测分歧率",
        Inches(5.35),
    )

    add_heading(doc, "7 结果解释", 1)
    add_body(
        doc,
        "投票集成的收益来自成员错误的互补。低多样性组中，树面对相同样本和相同特征，只是在极少数的"
        "特征排序平局上可能选择不同分支，因此它们的预测高度一致。多数票基本等于复制单树判断，"
        "无法纠正共同的偏差。"
    )
    add_body(
        doc,
        "高多样性组通过两种扰动改变树的视角。自助采样让不同树接触略有差异的乘客组合，随机特征子集"
        "迫使树在分裂时使用不同变量。结果是单棵树更容易受局部样本或局部特征影响，但多个错误模式"
        "不完全相同。多数票保留被更多树共同支持的模式，同时压低个别树的偶然错误。"
    )
    add_body(
        doc,
        "实验结果支持一个比“树越多越好”更具体的判断：集成需要非冗余的成员。多样性太低，集成的"
        "方差下降空间有限；多样性太高且单树过弱，也可能让投票失去稳定信号。本实验使用 25 棵树的"
        "组合得到正向收益，未继续扫描树数量或特征子集比例，因此不能据此确定全局最优参数。"
    )

    add_heading(doc, "8 局限与改进", 1)
    add_body(
        doc,
        "本实验只使用一个 891 条记录的公开数据集，结论不能直接外推到其他领域或规模更大的任务。"
        "交叉验证折之间共享同一批样本，50 个结果并非 50 份完全独立的数据。报告中的均值和标准差"
        "适合描述稳定性，但不宜把它们解释为独立重复实验的强显著性证据。"
    )
    add_body(
        doc,
        "预处理仍有改进空间。船舱缺失比例很高，将缺失统一编码为 Unknown 可能混合了不同舱位信息；"
        "年龄中位数填补也会压缩分布。后续可以比较缺失值指示变量、模型填补和分舱位填补的效果，"
        "并检验性别、舱位与票价之间的交互特征。"
    )
    add_body(
        doc,
        "高多样性组同时改变自助采样和随机特征，无法分别判断两种扰动的独立贡献。后续可以增加"
        "“仅自助采样”和“仅随机特征”两组消融实验，并扫描树数量、min_samples_leaf、特征子集比例，"
        "同时用重复交叉验证的配对差异评估稳定增益。"
    )

    add_heading(doc, "9 结论", 1)
    add_body(
        doc,
        "在本实验条件下，单纯训练多棵树并投票没有提高预测表现。只有通过自助采样和随机特征构造"
        "预测差异后，集成才在准确率、F1 和重复交叉验证 AUC 上超过单树。高多样性组的单树平均准确率"
        "低于原单树，但集成准确率显著更高，表明成员误差的互补性比成员自身绝对强弱更关键。"
    )
    add_body(
        doc,
        "实际应用时应同时优化多样性与成员质量。若目标侧重召回率，可以在当前集成概率基础上调整"
        "分类阈值；若要求更强稳健性，应通过更多独立数据集、参数消融和外部验证确认增益是否持续存在。"
    )

    add_heading(doc, "10 复现材料", 1)
    add_body(
        doc,
        "完整代码为 titanic_diversity_experiment.py，原始数据为 data/titanic.csv。运行代码会重新生成"
        "指标表、图表和 results.json。三组模型共享随机种子 2026，每组集成包含 25 棵树。"
        "报告中的主要数值来自 outputs/cv_metric_summary.csv 和 outputs/holdout_metrics.csv。"
    )
    add_body(
        doc,
        "复现命令：在实验目录执行 ..\\.venv\\Scripts\\python.exe .\\titanic_diversity_experiment.py。"
        "依赖版本记录在 requirements.txt 中。"
    )


def main():
    cv = pd.read_csv(OUTPUT_DIR / "cv_metric_summary.csv")
    holdout = pd.read_csv(OUTPUT_DIR / "holdout_metrics.csv")

    doc = Document()
    configure_document(doc)
    doc.core_properties.title = "集成学习多样性对泰坦尼克号生存预测性能的影响"
    doc.core_properties.subject = "决策树多数投票集成的对照实验"
    doc.core_properties.author = "实验报告"
    doc.core_properties.keywords = "集成学习, 决策树, 多样性, 泰坦尼克号"

    add_page_number_footer(doc.sections[0])
    add_cover(doc, cv, holdout)
    add_content(doc, cv, holdout)

    doc.save(REPORT_PATH)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
