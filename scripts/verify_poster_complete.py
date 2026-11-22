import fitz
import sys

def verify_poster(pdf_path):
    doc = fitz.open(pdf_path)
    page = doc[0]
    rect = page.rect
    blocks = page.get_text('blocks')
    print(f"=== RIGOROUS POSTER BOUNDARY & OVERLAP REPORT ===")
    print(f"File: {pdf_path}")
    print(f"Page size: {rect.width:.1f} x {rect.height:.1f} pt ({rect.width/72:.2f} x {rect.height/72:.2f} in)")
    print(f"Total extracted text blocks: {len(blocks)}")
    
    # 1. Pairwise text overlaps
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
                
    # 2. Page margin overflows (at least 15 pt margin from page bounds)
    page_overflows = []
    for b in blocks:
        r = fitz.Rect(b[:4])
        t = b[4].strip().replace('\n', ' ')
        if r.x0 < 15 or r.x1 > rect.width - 15 or r.y0 < 15 or r.y1 > rect.height - 15:
            page_overflows.append((t, r))
            
    print(f"Pairwise text overlaps: {len(overlaps)}")
    for t1, t2, inter in overlaps:
        print(f"  [!] OVERLAP: '{t1[:32]}' <---> '{t2[:32]}' ({inter.width:.1f}x{inter.height:.1f} pt)")
        
    print(f"Page margin overflows: {len(page_overflows)}")
    for t, r in page_overflows:
        print(f"  [!] MARGIN OVERFLOW: '{t[:40]}' at {r}")

    # 3. Check for forbidden keywords (UPES, Piyush, dates)
    forbidden = ["upes", "piyush", "rawat", "bhakti", "2026", "21/11/2026", "university"]
    forbidden_found = []
    for b in blocks:
        t = b[4].strip()
        for f in forbidden:
            if f in t.lower():
                forbidden_found.append((f, t.replace('\n', ' ')))
                
    print(f"Forbidden name/institute/date mentions: {len(forbidden_found)}")
    for f, t in forbidden_found:
        print(f"  [!] FORBIDDEN WORD '{f}': '{t[:50]}'")

    success = (len(overlaps) == 0 and len(page_overflows) == 0 and len(forbidden_found) == 0)
    if success:
        print(">>> SUCCESS: 0 Overlaps, 0 Overflows, 0 Forbidden Names/Dates. Clean & Compliant!")
        return 0
    else:
        print(">>> WARNING: Issues detected.")
        return 1

if __name__ == "__main__":
    code = verify_poster("understanding_and_study_guide/NewsGuard_Project_Defense_Poster.pdf")
    sys.exit(code)
