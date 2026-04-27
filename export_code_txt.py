import json
import os

def export_code():
    notebook_path = r"c:\Users\teknogenetik\Desktop\DLÖdev\Odev_Sifirdan.ipynb"
    output_txt = r"c:\Users\teknogenetik\Desktop\DLÖdev\AD_SOYAD_OGRENCINO_DL_S26.txt"
    
    try:
        with open(notebook_path, 'r', encoding='utf-8') as f:
            nb = json.load(f)
            
        with open(output_txt, 'w', encoding='utf-8') as f_out:
            f_out.write("# DERIN OGRENME DONEM ODEVI KOD DOSYASI\\n")
            f_out.write("# Ogr Ad Soyad: \\n")
            f_out.write("# Ogr No: \\n\\n")
            
            for index, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") == "code":
                    source = "".join(cell.get("source", []))
                    f_out.write(f"\\n# --- CELL {index + 1} ---\\n")
                    f_out.write(source + "\\n")
                    
        print(f"Başarıyla çıkartıldı: {output_txt}")
    except Exception as e:
        print(f"Hata: {e}")

if __name__ == '__main__':
    export_code()
