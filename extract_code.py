import json
import os

workspace_dir = r"c:\Users\teknogenetik\Desktop\DLÖdev"
notebook_path = os.path.join(workspace_dir, "Odev_Sifirdan.ipynb")
teslim_dir = os.path.join(workspace_dir, "teslim")
output_txt_path = os.path.join(teslim_dir, "Alper_Saygin_Etci_202213709003.txt")

os.makedirs(teslim_dir, exist_ok=True)

try:
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb_data = json.load(f)
        
    with open(output_txt_path, 'w', encoding='utf-8') as f:
        f.write("=== ALPER SAYGIN ETCI (202213709003) - DEEP LEARNING (DL) KOD DOSYASI ===\n\n")
        cell_count = 1
        for cell in nb_data.get('cells', []):
            if cell.get('cell_type') == 'code':
                source = cell.get('source', [])
                if source:
                    f.write(f"# CELL {cell_count}\n")
                    f.write("".join(source))
                    f.write("\n\n" + "-"*50 + "\n\n")
                    cell_count += 1
    print(f"Başarıyla çıkarıldı: {output_txt_path}")
except Exception as e:
    print(f"Hata oluştu: {e}")
