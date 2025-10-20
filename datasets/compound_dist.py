import Levenshtein

# 編集距離を計算する対象の文字列

# ファイルから化学式を1行ずつ読み取り
def read_chemical_formulas(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        # 各行をstrip()で余分な空白や改行を削除してリストに格納
        return [line.strip() for line in f if line.strip()]

file_path = "compound_list.txt"  # 化学式が記載されたtxtファイル
formulas = read_chemical_formulas(file_path)

target = "HC"

near = [[] for i in range(3)]
# 各化学式について編集距離を計算
for formula in formulas:
    distance = Levenshtein.distance(formula, target)
    if distance <= 3 and distance > 0:
        near[distance - 1].append(formula)

print(near)

