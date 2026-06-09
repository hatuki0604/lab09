from __future__ import annotations


def parse_policy_markdown(markdown_text: str) -> list[dict]:
    chunks = []
    lines = markdown_text.split("\n")
    
    current_h2 = ""
    current_h3 = ""
    current_content = []
    
    def save_chunk():
        if current_content and (current_h2 or current_h3):
            text = "\n".join(current_content).strip()
            if text:
                rendered_text = f"## {current_h2}\n"
                if current_h3:
                    rendered_text += f"### {current_h3}\n"
                rendered_text += text
                
                citation = f"{current_h2} > {current_h3}" if current_h3 else current_h2
                chunks.append({
                    "section_h2": current_h2,
                    "section_h3": current_h3,
                    "citation": citation,
                    "rendered_text": rendered_text,
                    "content": text
                })

    for line in lines:
        if line.startswith("## "):
            save_chunk()
            current_h2 = line[3:].strip()
            current_h3 = ""
            current_content = []
        elif line.startswith("### "):
            save_chunk()
            current_h3 = line[4:].strip()
            current_content = []
        else:
            current_content.append(line)
            
    save_chunk()
    return chunks
