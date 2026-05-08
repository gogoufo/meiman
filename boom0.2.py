import fitz
import os
import glob

# ====================== 配置区 ======================
INPUT_DIR = "input"          # 原始PDF目录
INPUTTU_BASE = "inputtu"     # 炸图输出父目录
ZOOM = 2.5                   # 2.5 是比较清晰又不会太大的值，越大越清晰但文件越大
# ==================================================

def init_env():
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(INPUTTU_BASE, exist_ok=True)

def pdf_to_images(pdf_path):
    pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
    output_dir = os.path.join(INPUTTU_BASE, f"{pdf_name}_input")
    os.makedirs(output_dir, exist_ok=True)

    print(f"🚀 正在炸图: {pdf_name}.pdf")
    
    try:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        
        for i in range(total_pages):
            page = doc[i]
            pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM))
            img_path = os.path.join(output_dir, f"{pdf_name}_page_{i+1:03d}.jpg")
            pix.save(img_path)
            print(f"   ✅ 第 {i+1:3d}/{total_pages} 页 → {img_path}")
        
        print(f"🎉 完成！共 {total_pages} 页，已保存至: {output_dir}\n")
    except Exception as e:
        print(f"❌ 错误处理文件 {pdf_path}: {e}")
    return output_dir

def scan_and_process_pdfs():
    pdf_files = glob.glob(os.path.join(INPUT_DIR, "*.pdf"))
    
    if not pdf_files:
        print("❌ input 目录下没有找到PDF文件！")
        print("请把PDF放到 input 文件夹后再运行")
        return
    
    print(f"发现 {len(pdf_files)} 个PDF，开始批量炸图...\n")
    
    for pdf_path in sorted(pdf_files):
        pdf_to_images(pdf_path)
    
    print("="*60)
    print("🎊 所有PDF炸图完成！")
    print(f"图片保存在: {os.path.abspath(INPUTTU_BASE)}")
    print("接下来你可以把这些文件夹直接扔到 autotou 里进行自动汉化啦～")
    print("="*60)

if __name__ == "__main__":
    init_env()
    scan_and_process_pdfs()
