LABEL_NAMES = {
    0: "blank",
    1: "horizontal line",
    2: "vertical line",
    3: "diagonal line",
}

def image_to_text(flat_image):
    grid = flat_image.reshape(8, 8)
    border = "+" + "-" * 8 + "+"
    lines = [border]

    for row in grid:
        characters = "".join("#" if pixel == 1 else " " for pixel in row)
        lines.append("|" + characters + "|")

    lines.append(border)
    return "\n".join(lines)