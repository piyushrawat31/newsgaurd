import fitz

def check_overlaps(pdf_path):
    doc = fitz.open(pdf_path)
    page = doc[0]
    blocks = page.get_text('blocks')
    print(f"Total text blocks: {len(blocks)}")
    
    overlaps = []
    for i in range(len(blocks)):
        b1 = blocks[i]
        r1 = fitz.Rect(b1[:4])
        t1 = b1[4].strip().replace('\n', ' ')
        for j in range(i + 1, len(blocks)):
            b2 = blocks[j]
            r2 = fitz.Rect(b2[:4])
            t2 = b2[4].strip().replace('\n', ' ')
            intersect = r1.intersect(r2)
            if not intersect.is_empty and intersect.width > 1 and intersect.height > 1:
                overlaps.append((t1, t2, intersect))
                
    print(f"Total overlaps found: {len(overlaps)}")
    for t1, t2, inter in overlaps:
        print(f"OVERLAP ({inter.width:.1f} x {inter.height:.1f} pt):")
        print(f"   A: {t1[:50]}")
        print(f"   B: {t2[:50]}")
        print("-" * 50)
    return len(overlaps)

if __name__ == "__main__":
    check_overlaps("understanding_and_study_guide/NewsGuard_Project_Defense_Poster.pdf")
