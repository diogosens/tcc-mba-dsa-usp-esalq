# libraries

import json

# functions

def read_txt_file(txt_file_path):
    with open(txt_file_path, 'r') as file:
        txt_file_lines = file.readlines()
    file.close()
    return txt_file_lines

def save_json_file(dict_file, output_json_file_path):
    with open(output_json_file_path, 'w') as json_file:
        json.dump(dict_file, json_file, indent=4)