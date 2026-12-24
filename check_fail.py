import argparse
import re
from collections import Counter
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

# 关闭 RDKit C++ 层的刷屏报错日志 / Suppress verbose RDKit C++ error logs
RDLogger.DisableLog("rdApp.*")

# 按 SAFE 语法单元精确切分，避免把 %11 里的 "11" 误判成单数字 "1" 重复
SAFE_UNIT_RE = re.compile(r"\[[^\]]+\]|%\(\d+\)|%\d{2}|Br|Cl|[A-Za-z]|[0-9]|[().=#/\\-]")
LINK_RE = re.compile(r"^(%\(\d+\)|%\d{2}|[1-9])$")

# 错误项中英双语映射 / Bilingual labels for topology & chemistry error types
ERROR_ZH_MAP = {
    "topo:empty_safe": "空SAFE字符串",
    "topo:bad_dots": "异常点号(.)",
    "topo:unbalanced_parens": "括号不匹配",
    "topo:empty_parens": "空括号()",
    "topo:link_after_open_paren": "左括号后直接跟连接符",
    "topo:same_atom_duplicate_link": "同原子重复连接符",
    "topo:orphan_linkage": "孤立连接符(未成对)",
    "topo:excess_linkage": "连接符超配(>2处)",
    "topo:disconnected_graph": "片段图不连通",
    "chem:smiles_parse_syntax_error": "SMILES语法解析失败",
    "chem:AtomValenceException": "原子化合价异常",
    "chem:KekulizeException": "凯库勒化(芳香环)失败",
    "chem:AtomKekulizeException": "原子凯库勒化失败",
    "chem:RingClosureException": "环闭合异常",
}


def format_error_label(err_key: str) -> str:
    """为错误键补充中文说明 / Append Chinese label to an error key if available"""
    zh = ERROR_ZH_MAP.get(err_key)
    return f"{err_key} ({zh})" if zh else err_key


def diagnose_safe_string(safe_str: str) -> dict:
    """对单条 SAFE 字符串做拓扑语法校验 + RDKit 精确化学问题诊断"""
    if not isinstance(safe_str, str) or not safe_str.strip() or safe_str.strip() == "nan":
        return {
            "primary_error": "empty_safe",
            "topo_errors": ["empty_safe"],
            "chem_errors": [],
            "n_frags": 0,
            "max_frag_len": 0,
        }

    topo_errors = []
    if safe_str.startswith(".") or safe_str.endswith(".") or ".." in safe_str:
        topo_errors.append("bad_dots")

    frags = safe_str.split(".")
    inter_link_frags = {}  # link_id -> [frag_idx, ...]

    for f_id, frag in enumerate(frags):
        # 1. 片段内括号平衡与空括号
        bal = 0
        unbal = False
        for ch in frag:
            if ch == "(":
                bal += 1
            elif ch == ")":
                bal -= 1
                if bal < 0:
                    unbal = True
                    break
        if bal != 0 or unbal:
            topo_errors.append("unbalanced_parens")
        if "()" in frag:
            topo_errors.append("empty_parens")

        # 2. 逐单元解析连接符，捕获 (4) 或 N11（同原子重复连接符）
        units = SAFE_UNIT_RE.findall(frag)
        frag_link_counts = Counter()
        for idx, u in enumerate(units):
            if LINK_RE.match(u):
                frag_link_counts[u] += 1
                if idx > 0 and units[idx - 1] == "(":
                    topo_errors.append("link_after_open_paren")
                if idx > 0 and units[idx - 1] == u:
                    topo_errors.append("same_atom_duplicate_link")

        # 片段内出现奇数次的连接符视为跨片段接口；偶数次视为片段内环闭合
        for lk, cnt in frag_link_counts.items():
            if cnt % 2 == 1:
                inter_link_frags.setdefault(lk, []).append(f_id)

    # 3. 跨片段连接符成对性
    if any(len(fl) == 1 for fl in inter_link_frags.values()):
        topo_errors.append("orphan_linkage")
    if any(len(fl) > 2 for fl in inter_link_frags.values()):
        topo_errors.append("excess_linkage")

    # 4. 片段图连通性 (Union-Find)
    parent = list(range(len(frags)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for fl in inter_link_frags.values():
        if len(fl) == 2:
            ra, rb = find(fl[0]), find(fl[1])
            if ra != rb:
                parent[rb] = ra
    if len({find(i) for i in range(len(frags))}) > 1:
        topo_errors.append("disconnected_graph")

    topo_errors = sorted(set(topo_errors))

    # 5. 直接用 RDKit 解析 SAFE（严格合法的 SAFE 本身即是合法 SMILES），捕捉精确化学异常
    chem_errors = []
    mol_nosan = Chem.MolFromSmiles(safe_str, sanitize=False)
    if mol_nosan is None:
        chem_errors.append("smiles_parse_syntax_error")
    else:
        problems = Chem.DetectChemistryProblems(mol_nosan)
        if problems:
            chem_errors = sorted({p.GetType() for p in problems})

    # 6. 归类主死因
    if topo_errors:
        primary = "topo:" + "+".join(topo_errors)
    elif chem_errors:
        primary = "chem:" + "+".join(chem_errors)
    else:
        primary = "strict_safe_ok"

    return {
        "primary_error": primary,
        "topo_errors": topo_errors,
        "chem_errors": chem_errors,
        "n_frags": len(frags),
        "max_frag_len": max((len(f) for f in frags), default=0),
    }


def get_morgan_envs(mol, radius: int) -> set:
    fp = AllChem.GetMorganFingerprint(mol, radius=radius)
    return set(fp.GetNonzeroElements().keys())


def build_train_env_reference(train_csv: str, smiles_col: str = "smiles"):
    """从训练集提取真实存在的无折叠 Morgan R1/R2 化学环境集合及规范化 SMILES 集合（用于化学真实度与新颖度检测）"""
    tdf = pd.read_csv(train_csv)
    if smiles_col not in tdf.columns:
        raise ValueError(
            f"训练集 CSV 必须包含 '{smiles_col}' 列，当前列为: {tdf.columns.tolist()} / "
            f"Train CSV must contain column '{smiles_col}', got: {tdf.columns.tolist()}"
        )

    r1_envs, r2_envs = set(), set()
    train_canon_smiles = set()
    n_train_disconnected = 0

    for smi in tdf[smiles_col].dropna().astype(str):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        train_canon_smiles.add(Chem.MolToSmiles(mol, canonical=True))
        if len(Chem.GetMolFrags(mol)) > 1:
            n_train_disconnected += 1
        r1_envs.update(get_morgan_envs(mol, 1))
        r2_envs.update(get_morgan_envs(mol, 2))

    print(
        f"[Train Ref / 训练集参考] "
        f"Loaded / 载入分子数: {len(tdf)} | "
        f"Unique Canonical / 唯一规范分子数: {len(train_canon_smiles)} | "
        f"Disconnected / 非单连通分子数: {n_train_disconnected} | "
        f"R1 Envs / R1环境数: {len(r1_envs)} | "
        f"R2 Envs / R2环境数: {len(r2_envs)}\n"
    )
    return r1_envs, r2_envs, train_canon_smiles


def analyze_csv(gen_csv: str, train_csv: str = None, large_frag_thresh: int = 50, show_examples: int = 5):
    df = pd.read_csv(gen_csv)
    if "smiles" not in df.columns or "safe" not in df.columns:
        raise ValueError(
            f"CSV 必须包含 'smiles' 和 'safe' 列，当前列为: {df.columns.tolist()} / "
            f"CSV must contain 'smiles' and 'safe' columns, got: {df.columns.tolist()}"
        )

    if train_csv:
        r1_ref, r2_ref, train_canon_ref = build_train_env_reference(train_csv)
    else:
        r1_ref, r2_ref, train_canon_ref = None, None, None

    stats = Counter()
    invalid_reasons = Counter()
    inv_item_counts = Counter()
    invalid_examples = {}  # primary_error -> [safe_str, ...]

    valid_canon_smiles = []
    valid_lens, invalid_lens = [], []
    valid_max_frags, invalid_max_frags = [], []
    valid_slash, invalid_slash = 0, 0

    # 按最大片段长度分层：区分普通线性切分 vs 大环/大PTM单片段
    large_frag_total, large_frag_valid = 0, 0
    normal_frag_total, normal_frag_valid = 0, 0

    r1_clean_cnt = 0
    r2_hit_rates = []

    for _, row in df.iterrows():
        smi = str(row["smiles"]).strip()
        sf = str(row["safe"]).strip()
        is_csv_valid = (smi.upper() != "INVALID") and (smi.lower() != "nan") and (len(smi) > 0)

        diag = diagnose_safe_string(sf)
        has_slash = ("/" in sf) or ("\\" in sf)
        is_large_frag = diag["max_frag_len"] >= large_frag_thresh

        if is_large_frag:
            large_frag_total += 1
            large_frag_valid += int(is_csv_valid)
        else:
            normal_frag_total += 1
            normal_frag_valid += int(is_csv_valid)

        if is_csv_valid:
            stats["csv_valid"] += 1
            valid_lens.append(len(sf))
            valid_max_frags.append(diag["max_frag_len"])
            valid_slash += int(has_slash)

            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                stats["csv_valid_but_rdkit_fail"] += 1
            else:
                canon_smi = Chem.MolToSmiles(mol, canonical=True)
                valid_canon_smiles.append(canon_smi)

                if len(Chem.GetMolFrags(mol)) > 1:
                    stats["valid_disconnected_multi_mol"] += 1
                else:
                    stats["strict_single_mol_valid"] += 1

                if diag["topo_errors"]:
                    stats["valid_lenient_with_topo_defect"] += 1
                max_ring = max((len(r) for r in mol.GetRingInfo().AtomRings()), default=0)
                if max_ring >= 12:
                    stats["valid_macrocycle_ring_ge12"] += 1

                if r1_ref is not None:
                    r1 = get_morgan_envs(mol, 1)
                    r2 = get_morgan_envs(mol, 2)
                    if r1.issubset(r1_ref):
                        r1_clean_cnt += 1
                    if r2:
                        r2_hit_rates.append(len(r2 & r2_ref) / len(r2))
        else:
            stats["csv_invalid"] += 1
            invalid_lens.append(len(sf))
            invalid_max_frags.append(diag["max_frag_len"])
            invalid_slash += int(has_slash)

            err_key = diag["primary_error"]
            invalid_reasons[err_key] += 1
            if len(invalid_examples.get(err_key, [])) < show_examples:
                invalid_examples.setdefault(err_key, []).append(sf)

            if diag["topo_errors"]:
                inv_item_counts["[Total / 总计] With Topology Errors / 含拓扑错误"] += 1
                for te in diag["topo_errors"]:
                    inv_item_counts[format_error_label(f"topo:{te}")] += 1
            else:
                inv_item_counts["[Total / 总计] Pure Chem/Syntax Errors (100% Valid Topo) / 纯化学语法错误"] += 1
                for ce in diag["chem_errors"]:
                    inv_item_counts[format_error_label(f"chem:{ce}")] += 1

    total = len(df)
    n_val = stats["csv_valid"]
    n_inv = stats["csv_invalid"]
    n_rdkit_valid = len(valid_canon_smiles)
    unique_valid_set = set(valid_canon_smiles)
    n_unique = len(unique_valid_set)

    print(f"================ 1. 总体合法率、唯一性与新颖度统计 / Overall Validity, Uniqueness & Novelty (n={total}) ================")
    print(f"CSV 标注合法 / CSV Marked VALID                              : {n_val:5d}/{total} ({n_val/max(total,1)*100:.2f}%)")
    if stats["csv_valid_but_rdkit_fail"] > 0:
        print(f"  ├─ CSV 标注合法但 RDKit 解析失败 / CSV Valid but RDKit Fail: {stats['csv_valid_but_rdkit_fail']:5d} ({stats['csv_valid_but_rdkit_fail']/max(n_val,1)*100:.2f}% of valid / 占合法)")
    print(f"  ├─ 严格单连通分子 (无 '.' 碎片) / Strict Single-Component  : {stats['strict_single_mol_valid']:5d}/{total} ({stats['strict_single_mol_valid']/max(total,1)*100:.2f}%)")
    print(f"  ├─ 断连多分子 (如末尾带 .N) / Disconnected Multi-Molecule  : {stats['valid_disconnected_multi_mol']:5d} ({stats['valid_disconnected_multi_mol']/max(n_val,1)*100:.2f}% of valid / 占合法)")
    print(f"  ├─ 含原始拓扑瑕疵 (宽松解码救回) / Lenient Topo Defect     : {stats['valid_lenient_with_topo_defect']:5d} ({stats['valid_lenient_with_topo_defect']/max(n_val,1)*100:.2f}% of valid / 占合法)")
    print(f"  └─ 大环分子 (最大环 >= 12原子) / Macrocycles (Ring >= 12)  : {stats['valid_macrocycle_ring_ge12']:5d} ({stats['valid_macrocycle_ring_ge12']/max(n_val,1)*100:.2f}% of valid / 占合法)")
    print(f"CSV 标注非法 / CSV Marked INVALID                            : {n_inv:5d}/{total} ({n_inv/max(total,1)*100:.2f}%)")

    # 唯一性 / Uniqueness
    print(f"唯一性 (去重有效/全部有效) / Uniqueness (Unique / Valid)     : {n_unique:5d}/{n_rdkit_valid} ({n_unique/max(n_rdkit_valid,1)*100:.2f}%)")

    # 新颖度与化学真实度 / Novelty & Chemical Fidelity
    if train_canon_ref is not None and n_rdkit_valid > 0:
        n_novel_unique = len(unique_valid_set - train_canon_ref)
        n_novel_all_valid = sum(1 for s in valid_canon_smiles if s not in train_canon_ref)
        print(f"新颖度 (去重口径) / Novelty (Novel Unique / Unique Valid)    : {n_novel_unique:5d}/{n_unique} ({n_novel_unique/max(n_unique,1)*100:.2f}%)")
        print(f"新颖度 (全量口径) / Novelty (Novel Valid / All Valid)        : {n_novel_all_valid:5d}/{n_rdkit_valid} ({n_novel_all_valid/max(n_rdkit_valid,1)*100:.2f}%)")
        print(f"  [化学真实度 / Chem Fidelity] R1 零幻觉比例 / R1 Zero-Halluc: {r1_clean_cnt:5d}/{n_rdkit_valid} ({r1_clean_cnt/max(n_rdkit_valid,1)*100:.2f}% of valid / 占合法)")
        print(f"  [化学真实度 / Chem Fidelity] R2 环境平均命中 / Mean R2 Hit : {sum(r2_hit_rates)/max(len(r2_hit_rates),1)*100:.2f}%")
    elif train_canon_ref is None:
        print("新颖度 / Novelty                                             : N/A (未提供 --train_csv / requires --train_csv)")

    print("\n================ 2. 长度、大片段与斜杠特征对比 / Length, Large-Fragment & Stereo-Slash Stats ================")
    print(f"SAFE 平均字符长度 / Mean SAFE Length        -> Valid (合法): {sum(valid_lens)/max(n_val,1):6.1f} | Invalid (非法): {sum(invalid_lens)/max(n_inv,1):6.1f}")
    print(f"最大单片段平均长度 / Mean Max Frag Length   -> Valid (合法): {sum(valid_max_frags)/max(n_val,1):6.1f} | Invalid (非法): {sum(invalid_max_frags)/max(n_inv,1):6.1f}")
    print(f"含 '/' 或 '\\' 比例 / Stereo-Slash Ratio     -> Valid (合法): {valid_slash/max(n_val,1)*100:5.1f}% | Invalid (非法): {invalid_slash/max(n_inv,1)*100:5.1f}%")
    print(f"分层合法率 [常规片段 max_frag <  {large_frag_thresh}] / Stratified Validity [Normal Frag]      : {normal_frag_valid}/{normal_frag_total} ({normal_frag_valid/max(normal_frag_total,1)*100:.2f}%)")
    print(f"分层合法率 [大环/大PTM max_frag >= {large_frag_thresh}] / Stratified Validity [Large Frag]       : {large_frag_valid}/{large_frag_total} ({large_frag_valid/max(large_frag_total,1)*100:.2f}%)")

    print("\n================ 3. INVALID 拆解：单项缺陷占比 / INVALID Breakdown: Individual Defect Rates ================")
    for k, v in inv_item_counts.most_common():
        print(f"  {k}: {v:5d} ({v/max(n_inv,1)*100:5.1f}% of invalid / 占非法)")

    print("\n================ 4. INVALID 组合死因 Top 15 / Top 15 Combined INVALID Root Causes ===================")
    for k, v in invalid_reasons.most_common(15):
        print(f"  {k:50s}: {v:5d} ({v/max(n_inv,1)*100:5.1f}% of invalid / 占非法)")

    if show_examples > 0 and invalid_reasons:
        print(f"\n================ 5. 高频死因样例抽查 (Top 3 类别) / Top 3 Failure Mode Examples ===============")
        for err_key, _ in invalid_reasons.most_common(3):
            print(f"\n--- [{err_key}] ---")
            for s in invalid_examples[err_key][:show_examples]:
                print(" ", s[:180] + ("..." if len(s) > 180 else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SAFE/SMILES 生成质量评估脚本 / Evaluation script for generated SAFE/SMILES strings"
    )
    parser.add_argument("--gen_csv", type=str, required=True, help="生成的 smiles,safe CSV 路径 / Path to generated CSV with smiles,safe columns")
    parser.add_argument("--train_csv", type=str, default=None, help="可选：训练集 CSV 路径（用于 Novelty 新颖度与 R1/R2 化学真实度检测）/ Optional train CSV path for Novelty & R1/R2 fidelity")
    parser.add_argument("--large_frag_thresh", type=int, default=50, help="判定大环/大PTM单片段的字符长度阈值 / Length threshold for large/macrocycle fragments")
    parser.add_argument("--show_examples", type=int, default=2, help="每类 Top 死因打印几条样例 / Number of examples per top failure category")
    args = parser.parse_args()

    analyze_csv(args.gen_csv, args.train_csv, args.large_frag_thresh, args.show_examples)