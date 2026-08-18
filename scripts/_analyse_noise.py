"""
Analyse the raw PDF dump to surface every distinct noise pattern.
Prints concrete examples from the actual text.
"""
import sys, re
sys.path.insert(0, ".")
from app.ingestion.pdf_loader import load_pdf
docs = load_pdf("data/raw/biomedicines-12-01543.pdf")

print("\n--- 1. RUNNING HEADERS (per-page journal header) ---")
header_re = re.compile(r'Biomedicines \d{4}, \d+, \d+\s+\d+ of \d+')
for doc in docs:
    hits = header_re.findall(doc.page_content)
    if hits:
        print(f"  Page {doc.metadata['page']}: {hits}")

# 2. Duplicate peer-review block
print("\n--- 2. DUPLICATE 'FOR PEER REVIEW' BLOCKS ---")
peer_re = re.compile(r'Biomedicines \d{4}, \d+, x FOR PEER REVIEW \d+ of \d+')
for doc in docs:
    hits = peer_re.findall(doc.page_content)
    if hits:
        print(f"  Page {doc.metadata['page']}: DUPLICATE BLOCK DETECTED")

# 3. Hyphenated line breaks (soft hyphens at end of line)
print("\n--- 3. HYPHENATED LINE BREAKS (word split across lines) ---")
hyph_re = re.compile(r'(\w+-\n\w+)')
examples = []
for doc in docs[:6]:
    hits = hyph_re.findall(doc.page_content)
    examples.extend(hits[:3])
print(f"  Examples: {examples[:10]}")

# 4. Citation patterns
print("\n--- 4. INLINE CITATION PATTERNS ---")
cit_re = re.compile(r'\[\d+(?:[,\u2013\-]\d+)*\]')
total = 0
sample = []
for doc in docs:
    hits = cit_re.findall(doc.page_content)
    total += len(hits)
    sample.extend(hits[:2])
print(f"  Total citation references found: {total}")
print(f"  Samples: {list(set(sample))[:12]}")

# 5. Ligature characters
print("\n--- 5. LIGATURE / UNICODE ARTIFACTS ---")
ligature_chars = {'\\ufb01': 'fi', '\\ufb02': 'fl', '\\u00a0': 'NBSP',
                  '\\u2013': 'en-dash', '\\u2014': 'em-dash'}
for doc in docs[:5]:
    raw = repr(doc.page_content)
    for code, name in ligature_chars.items():
        if code in raw:
            print(f"  Page {doc.metadata['page']}: {name} ({code}) found")

# 6. DOI / URL lines
print("\n--- 6. DOI / URL LINES ---")
url_re = re.compile(r'https?://\S+')
for doc in docs[:3]:
    hits = url_re.findall(doc.page_content)
    if hits:
        print(f"  Page {doc.metadata['page']}: {hits[:3]}")

# 7. Figure / table caption labels
print("\n--- 7. FIGURE / TABLE CAPTION ARTIFACTS ---")
fig_re = re.compile(r'Figure \d+\.|Table \d+\.')
for doc in docs:
    hits = fig_re.findall(doc.page_content)
    if hits:
        print(f"  Page {doc.metadata['page']}: {hits}")

# 8. Spaced-out characters (from PDF column artifacts)
print("\n--- 8. SPACED-OUT CHARACTERS (PDF column artifacts) ---")
spaced_re = re.compile(r'(?:\b\w\s){4,}')
for doc in docs:
    hits = spaced_re.findall(doc.page_content)
    if hits:
        print(f"  Page {doc.metadata['page']}: {hits[:2]}")

# 9. Multiple newlines
print("\n--- 9. MULTIPLE CONSECUTIVE NEWLINES ---")
nl_re = re.compile(r'\n{3,}')
for doc in docs:
    hits = nl_re.findall(doc.page_content)
    if hits:
        print(f"  Page {doc.metadata['page']}: {len(hits)} triple+ newlines")

# 10. Sidebar / metadata block on page 0
print("\n--- 10. PAGE 0 SIDEBAR METADATA BLOCK ---")
p0 = docs[0].page_content[:600]
print(repr(p0))

# 11. References section start
print("\n--- 11. REFERENCES SECTION ---")
for doc in docs:
    if 'References' in doc.page_content[:50] or doc.page_content.strip().startswith('References'):
        print(f"  References section starts at page {doc.metadata['page']}")

# 12. Cross-ref tags
print("\n--- 12. [CrossRef] / [PubMed] TAGS IN REFERENCES ---")
crossref_re = re.compile(r'\[CrossRef\]|\[PubMed\]|\[Google Scholar\]')
for doc in docs:
    hits = crossref_re.findall(doc.page_content)
    if hits:
        print(f"  Page {doc.metadata['page']}: {len(hits)} tags -> {hits[:4]}")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
