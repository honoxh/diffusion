import sys, os
sys.stdout.reconfigure(encoding="utf-8")
os.chdir("D:/Postgraduate/Underwater/mel_diffusion")
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(11)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

def h(text, level=1):
    hd = doc.add_heading(text, level=level)
    for r in hd.runs:
        r.font.color.rgb = RGBColor(0, 0, 0)
    return hd

def tbl(headers, rows):
    t = doc.add_table(rows=1+len(rows), cols=len(headers))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, hd in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = hd
        for p in c.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs: r.bold = True; r.font.size = Pt(10)
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            c = t.rows[ri+1].cells[ci]; c.text = str(val)
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs: r.font.size = Pt(10)
    doc.add_paragraph("")

def p(text, bold=False, italic=False):
    pg = doc.add_paragraph()
    r = pg.add_run(text); r.bold = bold; r.italic = italic
    return pg

# === TITLE ===
t = doc.add_heading("水声调制识别 - Mel-Diffusion 数据增强复现工作报告", 0)
for r in t.runs: r.font.color.rgb = RGBColor(0, 51, 102)
doc.add_paragraph("")

# === PART 1 ===
h("一、论文复现主要内容与创新点实现", 1)
p("原论文：Diffusion Model-Based Data Augmentation With Mel Spectrogram for Automatic Modulation Recognition in Underwater Acoustic Communication（Huang, Fan & Su, IEEE IoT J. 2026）", italic=True)
p("实验数据集：Trestle 水声数据集（青岛，2020），7类调制（2FSK、4FSK、2PSK、4PSK、16QAM、64QAM、OFDM），每类200条，共1400条信号。")

h("1.1 论文三大创新点及复现方案", 2)
tbl(["#", "创新点", "原文描述", "复现方案"], [
    ["1", "Mel预处理+Griffin-Lim重建", "将时域信号转为Mel频谱图，并可逆重建回时域", "实现MelProcessor，与DualClassifier配合"],
    ["2", "Mel-Diffusion扩散模型", "以Mel频谱图为生成空间，DDPM+DiT Transformer", "完整管线：1000步加噪、8层Transformer、AdaLN、DDIM 200步"],
    ["3", "DPFFN（深度可分离FFN）", "Depthwise Conv+Pointwise Conv替代MLP", "Transformer Block中实现DPFFN"],
])

h("1.2 额外改进工作", 2)
tbl(["改进点", "说明", "效果"], [
    ["I/Q DualClassifier", "希尔伯特变换提取I/Q信号替代GL重建", "97.46% vs 96.98%（+0.48%）"],
    ["分布对齐", "生成数据按类别均值/标准差对齐到真实分布", "无对齐为负优化，对齐后稳定提升"],
    ["定向增强", "只增强弱类（2PSK、4PSK、16QAM）", "均匀+1.43%，定向+2.69%"],
    ["多采样率实验", "保持频率分辨率不变，验证不同采样率", "84kHz为最佳性价比选择"],
])

h("1.3 实验全流程", 2)
p("原始信号（.mat）→ Mel频谱图预处理 → 扩散模型训练（150K步）→ DDIM生成增强数据 → 分布对齐 → 分类器A/B对比")
doc.add_page_break()

# === PART 2 ===
h("二、实验参数说明", 1)
p("以下表格列出全部实验参数，标注论文来源及修改原因。")

h("2.1 信号处理参数", 2)
tbl(["参数", "中文名", "值", "说明", "备注"], [
    ["SAMPLE_RATE", "采样率", "336000 Hz", "Trestle数据集原始采样率", "自行设定"],
    ["N_FFT", "FFT点数", "3584", "频率分辨率93.75Hz/bin", "论文推导"],
    ["HOP_LENGTH", "帧移", "896", "75%窗口重叠", "论文推导"],
    ["N_MELS", "Mel滤波器个数", "128", "与论文一致", "论文"],
    ["F_MIN/F_MAX", "最小/最大频率", "8000/20000 Hz", "对应14kHz载波带宽", "自行设定"],
    ["PATCH_SIZE", "图块大小", "4", "Patch=4x4", "论文"],
])

h("2.2 扩散模型架构参数", 2)
tbl(["参数", "中文名", "值", "说明", "备注"], [
    ["DIFFUSION_TIMESTEPS", "扩散步数", "1000", "标准DDPM设置", "论文"],
    ["HIDDEN_SIZE", "隐藏层维度", "192", "模型嵌入维度", "论文"],
    ["DEPTH", "网络深度", "8", "Transformer Block层数", "论文"],
    ["NUM_HEADS", "注意力头数", "8", "多头注意力", "论文"],
    ["MLP_RATIO", "FFN扩展比", "4", "隐藏层扩展倍率", "论文"],
    ["DROPOUT", "丢弃率", "0.0", "无Dropout", "论文"],
    ["DPFFN_DW_KERNEL", "深度卷积核大小", "3", "Depthwise Conv", "论文"],
])

h("2.3 训练参数", 2)
tbl(["参数", "中文名", "值", "说明", "备注"], [
    ["BATCH_SIZE", "批次大小", "8", "4GB VRAM（RTX 3050）限制", "硬件限制修改"],
    ["LEARNING_RATE", "学习率", "5e-5", "因批次减小而降低", "自行调优"],
    ["TRAIN_ITERS", "训练迭代次数", "150000", "与论文一致", "论文"],
    ["ADAM_BETAS", "Adam动量参数", "(0.9,0.999)", "标准设置", "论文"],
    ["ADAM_WEIGHT_DECAY", "权重衰减", "0.01", "标准AdamW设置", "论文"],
    ["LR_SCHEDULER", "学习率调度", "cosine", "余弦退火", "论文"],
    ["LR_WARMUP_STEPS", "预热步数", "2000", "原文未明确给出", "自行设定"],
    ["USE_AMP", "混合精度", "False", "FP16在4GB VRAM下不稳定", "硬件限制修改"],
    ["GRADIENT_ACCUM_STEPS", "梯度累积步数", "1", "未使用", "-"],
])

h("2.4 DDIM采样参数", 2)
tbl(["参数", "中文名", "值", "说明", "备注"], [
    ["DDIM_SAMPLING_STEPS", "DDIM采样步数", "200", "加速采样（1000到200）", "论文"],
    ["DDIM_ETA", "随机性系数", "0.0", "确定性采样", "论文"],
    ["GUIDANCE_SCALE", "CFG引导强度", "1.0", "小数据GS=1.0优于2.0", "自行调优"],
])

h("2.5 分类器参数", 2)
tbl(["参数", "中文名", "值", "说明", "备注"], [
    ["CLASSIFIER_LR", "分类器学习率", "0.001", "原文未给出", "自行设定"],
    ["CLASSIFIER_EPOCHS", "训练轮数", "200", "原文未给出", "自行设定"],
    ["CLASSIFIER_BATCH", "批次大小", "64", "原文未给出", "自行设定"],
    ["GRIFFIN_LIM_ITER", "GL迭代次数", "60", "原文50次，实际用60次", "接近论文"],
])

h("2.6 数据划分", 2)
tbl(["参数", "中文名", "值", "说明", "备注"], [
    ["TRAIN_SPLIT", "训练集比例", "0.7", "原文2:1:2，改为70%", "自行调整"],
    ["VAL_SPLIT", "验证集比例", "0.15", "同上", "自行调整"],
    ["TEST_SPLIT", "测试集比例", "0.15", "同上", "自行调整"],
    ["-", "样本数", "980/210/211", "训练/验证/测试", "-"],
])
doc.add_page_break()

# === PART 3 ===
h("三、降采样频率实验结果", 1)
h("3.1 实验设计", 2)
p("保持频率分辨率93.75Hz/bin不变，等比缩放N_FFT和Hop Length，仅对比完整扩散训练的4种采样率。")
p("公式：N_FFT = 采样率/93.75，Hop = N_FFT/4")

tbl(["采样率", "N_FFT", "Hop", "信号长度", "计算量比"], [
    ["336 kHz（原始）", "3584", "896", "50000", "100%"],
    ["84 kHz", "896", "224", "12500", "25%"],
    ["56 kHz", "597", "149", "8334", "17%"],
    ["48 kHz", "512", "128", "7143", "14%"],
])

h("3.2 Mel分类器基线（无增强）", 2)
p("总体准确率：")
tbl(["排名", "采样率", "测试准确率"], [
    ["1", "84 kHz", "97.63%"],
    ["2", "48 kHz", "97.16%"],
    ["3", "336 kHz", "96.68%"],
    ["3", "56 kHz", "96.68%"],
])
p("各类准确率：")
tbl(["调制类型", "336 kHz", "84 kHz", "56 kHz", "48 kHz"], [
    ["2FSK", "100.00%", "100.00%", "100.00%", "100.00%"],
    ["4FSK", "100.00%", "100.00%", "100.00%", "100.00%"],
    ["2PSK", "89.29%", "96.43%", "96.43%", "82.14%"],
    ["4PSK", "89.19%", "86.49%", "94.59%", "89.19%"],
    ["16QAM", "96.30%", "100.00%", "100.00%", "96.30%"],
    ["64QAM", "100.00%", "100.00%", "100.00%", "100.00%"],
    ["OFDM", "100.00%", "100.00%", "100.00%", "100.00%"],
])
h("3.3 数据增强+多模态融合——各类别准确率", 2)
p("完整管线：扩散模型训练→DDIM生成增强数据→分布对齐→多模态分类器对比。统一测试集。")

p("336 kHz：", bold=True)
tbl(["方案", "整体", "2FSK", "4FSK", "2PSK", "4PSK", "16QAM", "64QAM", "OFDM"], [
    ["Mel-only（基线）", "95.71%", "100%", "100%", "90%", "86%", "95%", "100%", "100%"],
    ["Mel+均匀增强", "97.14%", "100%", "100%", "95%", "91%", "100%", "100%", "100%"],
    ["I/Q Dual（基线）", "97.46%", "100%", "100%", "92%", "95%", "100%", "100%", "100%"],
    ["Dual+定向增强", "99.05%", "100%", "100%", "98%", "91%", "100%", "100%", "100%"],
])

p("84 kHz：", bold=True)
tbl(["方案", "整体", "2FSK", "4FSK", "2PSK", "4PSK", "16QAM", "64QAM", "OFDM"], [
    ["Mel-only（基线）", "95.73%", "100%", "100%", "95%", "84%", "96%", "100%", "100%"],
    ["Mel+增强", "97.16%", "100%", "100%", "98%", "86%", "100%", "100%", "100%"],
    ["I/Q Dual+增强", "97.63%", "100%", "100%", "98%", "89%", "100%", "100%", "100%"],
])

p("56 kHz：", bold=True)
tbl(["方案", "整体", "2FSK", "4FSK", "2PSK", "4PSK", "16QAM", "64QAM", "OFDM"], [
    ["Mel-only（基线）", "98.10%", "100%", "100%", "96%", "95%", "100%", "100%", "100%"],
    ["Mel+增强", "96.21%", "100%", "100%", "94%", "85%", "100%", "100%", "100%"],
    ["I/Q Dual+增强", "97.63%", "100%", "100%", "97%", "92%", "100%", "100%", "100%"],
])

p("48 kHz：", bold=True)
tbl(["方案", "整体", "2FSK", "4FSK", "2PSK", "4PSK", "16QAM", "64QAM", "OFDM"], [
    ["Mel-only（基线）", "97.16%", "100%", "100%", "82%", "89%", "96%", "100%", "100%"],
    ["Mel+增强", "96.21%", "100%", "100%", "79%", "89%", "100%", "100%", "100%"],
    ["I/Q Dual+增强", "98.58%", "100%", "100%", "86%", "93%", "100%", "100%", "100%"],
])

h("3.4 各类别受降采样影响分析", 2)
tbl(["调制类型", "受影响程度", "趋势分析"], [
    ["2FSK / 4FSK", "不受影响", "所有采样率均100%，频率特征简单稳定"],
    ["64QAM / OFDM", "不受影响", "所有采样率均100%，特征鲁棒性强"],
    ["16QAM", "轻微影响", "336kHz 96.3%→降采样部分可达100%"],
    ["4PSK", "显著影响", "336kHz 89.2%→56kHz 94.6%，降采样反升"],
    ["2PSK", "影响最大", "84kHz=96.4%（最佳），48kHz=82.1%（过度降采样）"],
])

p("关键发现：", bold=True)
p("- 2PSK是唯一在低频带上出现反转的类别，84kHz为最佳采样率")
p("- 4PSK随适度降采样反而提升（去除了高频噪声干扰）")
p("- FSK和OFDM完全不受采样率影响，特征集中在低频/载波区域")
p("- I/Q Dual增强普遍优于Mel-only增强，尤其在弱类上表现更稳定")

h("3.5 各采样率最佳可达准确率", 2)
tbl(["排名", "采样率", "最佳方案", "最佳准确率"], [
    ["1", "336 kHz", "Dual+定向增强", "99.05%"],
    ["2", "48 kHz", "I/Q Dual+增强", "98.58%"],
    ["3", "84 kHz", "I/Q Dual+增强", "97.63%"],
    ["3", "56 kHz", "I/Q Dual+增强", "97.63%"],
])

h("3.6 降采样优势与劣势", 2)
pg = doc.add_paragraph(); r = pg.add_run("优势："); r.bold = True
p("- 计算量大降：84kHz信号长度仅为336kHz的25%，扩散模型训练速度提升4倍")
p("- 准确率反升：84kHz（97.63%）反超336kHz（96.68%），56kHz基线更高达98.10%")
p("- 弱类更优：2PSK从89.29%（336kHz）升至96.43%（84kHz/56kHz），降采样有效滤除高频噪声，使依赖相位特征的PSK信号识别更清晰")
p("- 高频噪声去除后，2PSK和4PSK的相位特征更清晰")
p("- I/Q Dual增强在所有采样率下一致有效，且对弱类改善最明显")
pg = doc.add_paragraph(); r = pg.add_run("劣势："); r.bold = True
p("- 48kHz接近Nyquist极限（14kHz载波需>=28kHz），2PSK骤降至82.14%")
p("- Mel增强在高基线时失效：56kHz基线98.10%，增强后反降至96.21%")
p("- 扩散模型不能跨采样率复用，每种采样率需单独训练一个模型")
p("- 336kHz仍持最佳记录99.05%（Dual+定向增强），追求极致性能时不可替代")

h("3.7 关键结论", 2)
p("- 84kHz以25%计算量达到与336kHz同级甚至更优的性能，是最佳性价比选择")
p("- I/Q Dual增强在所有采样率下均为正提升，Mel-only增强在某些场景可能失效")
p("- 适度降采样（84kHz-56kHz）可通过去除高频噪声使2PSK/4PSK等弱类受益")
p("- 336kHz仍持最佳记录99.05%，适合追求极致性能的场景")
p("- 48kHz过度降采样，2PSK严重受损，不推荐作为主要采样率")

doc.save("work_report.docx")
print("OK")
