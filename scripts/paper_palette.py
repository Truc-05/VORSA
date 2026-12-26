"""Shared palette and typography for the VORSA manuscript figures."""

NAVY = '#193b64'
BLUE = '#497eaf'
SKY = '#bed5e8'
PALE_BLUE = '#e8f1f8'
BRICK = '#a92e2a'
ORANGE = '#cc6e2c'
PEACH = '#f6cfab'
PALE_WARM = '#fff1e4'
DARK_BRICK = '#752a24'
NEUTRAL = '#fbfaf8'
GRID = '#d5e1ea'
INK = '#151d26'


ARIAL_MATH = {
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',
    'mathtext.bfit': 'Arial:italic:bold',
    'mathtext.sf': 'Arial',
    'mathtext.tt': 'Arial',
    'mathtext.cal': 'Arial:italic',
    'mathtext.fallback': 'stix',
}


def format_paper_text(fig, scale):
    """Apply consistent type after the axes and legends have created their labels."""
    from matplotlib.text import Text

    fig.canvas.draw()
    for label in fig.findobj(Text):
        label.set_fontfamily('Arial')
        label.set_fontsize(label.get_fontsize() * scale)
        label.set_math_fontfamily('custom')
