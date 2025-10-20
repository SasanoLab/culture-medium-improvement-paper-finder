def process_line(line):
    # 行に対して何らかの処理を行う関数（ここでは大文字に変換）
    l = line.split("- ")
    if len(l) > 1:
        return l[-1]
    else:
        return ""

def read_and_write_file(input_file_path, output_file_path):
    with open(input_file_path, 'r', encoding='utf-8') as infile, open(output_file_path, 'w', encoding='utf-8') as outfile:
        for line in infile:
            processed_line = process_line(line)
            if processed_line != "":
                outfile.write(processed_line)

# 入力ファイルと出力ファイルのパスを指定
input_file_path = 'compound_list_raw.txt'
output_file_path = 'compound_list.txt'

# ファイルの読み込みと書き出しを実行
read_and_write_file(input_file_path, output_file_path)