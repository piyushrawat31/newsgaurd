import fitz
import sys

def verify_poster(pdf_path):
    doc = fitz.open(pdf_path)
    page = doc[0]
    rect = page.rect
    blocks = page.get_text('blocks')
    print(f"=== POSTER VERIFICATION REPORT ===")
    print(f"File: {pdf_path}")
    print(f"Page size: {rect.width:.1f} x {rect.height:.1f} pt ({rect.width/72:.2f} x {rect.height/72:.2f} in)")
    print(f"Total extracted text blocks: {len(blocks)}")
    
    # 1. Check pairwise overlaps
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
            if not intersect.is_empty and (intersect.width > 0.5 or intersect.height > 0.5):
                overlaps.append((t1, t2, intersect))
                
    # 2. Check page margin overflows (must stay within 15 pt of edges)
    overflows = []
    for b in blocks:
        r = fitz.Rect(b[:4])
        t = b[4].strip().replace('\n', ' ')
        if r.x0 < 15 or r.x1 > rect.width - 15 or r.y0 < 15 or r.y1 > rect.height - 15:
            overflows.append((t, r))
            
    print(f"Pairwise text overlaps: {len(overlaps)}")
    for t1, t2, inter in overlaps:
        print(f"  [!] OVERLAP: '{t1[:30]}' <---> '{t2[:30]}' ({inter.width:.1f}x{inter.height:.1f} pt)")
        
    print(f"Page margin overflows: {len(overflows)}")
    for t, r in overflows:
        print(f"  [!] OVERFLOW: '{t[:40]}' at {r}")
        
    if len(overlaps) == 0 and len(overflows) == 0:
        print(">>> SUCCESS: 0 Overlaps and 0 Overflows. Poster layout is 100% clean and pristine!")
        return 0
    else:
        print(">>> WARNING: Collisions or overflows detected.")
        return 1

if __name__ == "__main__":
    code = verify_poster("understanding_and_study_guide/NewsGuard_Project_Defense_Poster.pdf")
    sys.exit(code)
