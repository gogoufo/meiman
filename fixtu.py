import os, glob
from PIL import Image
from tqdm import tqdm

# --- [配置区] ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.join(BASE_DIR, "outputtu")  # 读取汉化后的图片
FINAL_PDF_DIR = os.path.join(BASE_DIR, "output_pdf") # PDF最终存放地

def images_to_pdf():
    # 1. 初始化 PDF 存放目录
    os.makedirs(FINAL_PDF_DIR, exist_ok=True)
    
    # 2. 扫描 outputtu 目录
    # 我们先看看里面是直接放的图片，还是按文件夹分的漫画
    sub_dirs = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]
    
    # 如果没有子文件夹，就直接处理 outputtu 根目录下的图片
    tasks = sub_dirs if sub_dirs else ["."]

    for task in tasks:
        current_path = os.path.normpath(os.path.join(SOURCE_DIR, task))
        pdf_name = f"{task if task != '.' else 'Combined_Manga'}.pdf"
        output_pdf_path = os.path.join(FINAL_PDF_DIR, pdf_name)

        # 3. 获取并排序图片
        img_list = []
        extensions = ('*.jpg', '*.jpeg', '*.png', '*.webp')
        for ext in extensions:
            img_list.extend(glob.glob(os.path.join(current_path, ext)))
        
        # 核心：一定要排序，否则页码是乱的
        img_list.sort() 

        if not img_list:
            print(f"⚠️ 跳过 {task}：没找到图片。")
            continue

        print(f"📦 正在合成: {pdf_name} (共 {len(img_list)} 页)")

        # 4. 转换并合并
        pdf_pages = []
        try:
            # 先打开第一张图作为基准
            first_img = Image.open(img_list[0]).convert('RGB')
            
            # 依次处理后续图片
            for img_p in tqdm(img_list[1:], desc="合成中"):
                img = Image.open(img_p).convert('RGB')
                pdf_pages.append(img)
            
            # 保存为 PDF
            first_img.save(output_pdf_path, save_all=True, append_images=pdf_pages)
            
            # 关闭文件释放内存
            first_img.close()
            for img in pdf_pages: img.close()
            
            print(f"✅ 合成成功: {output_pdf_path}")
        except Exception as e:
            print(f"❌ 合成失败 {pdf_name}: {e}")

if __name__ == "__main__":
    images_to_pdf()
    print("\n指挥官，PDF 转换任务已收官！下午回来咱就开搞 vLLM。🍺")