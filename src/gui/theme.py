"""Shared style for the FITS viewer, instrument setup and analysis."""

THEME = '''
QMainWindow, QDialog, QMessageBox {background: #0b1321;}
QWidget {color: #e6edf7; font-size: 13px;}
QLabel {background: transparent;}
QLabel#brand {color: #72e7ce; font-size: 20px; font-weight: 700; padding: 6px 26px 6px 8px;}
QLabel#metric {color: #9af4de; font-size: 14px; font-weight: 600; padding: 4px;}
QLabel#muted, QStatusBar {color: #a1b5cd; padding: 5px;}
QToolBar {background: #101e30; spacing: 8px; padding: 10px; border-bottom: 1px solid #253549;}
QToolBar::separator {background: #32425a; width: 1px; margin: 6px;}
QPushButton, QToolButton {background: #1b2c42; color: #e7f0ff; padding: 8px 13px;
    border: 1px solid #30445e; border-radius: 6px; font-weight: 600;}
QPushButton:hover, QToolButton:hover {background: #294663; border-color: #6092bb;}
QPushButton#primary, QToolButton#primary {background: #63e0c3; color: #072820; border-color: #63e0c3;}
QPushButton#primary:hover, QToolButton#primary:hover {background: #95f3de;}
QPushButton:disabled, QToolButton:disabled {background: #1b2939; color: #77869b;}
QFrame#panel, QGroupBox {background: #121f31; border: 1px solid #2a3a50; border-radius: 9px;}
QGroupBox {margin-top: 12px; padding: 15px 6px 4px; font-weight: 600;}
QGroupBox::title {subcontrol-origin: margin; left: 12px; padding: 1px 5px; color: #83e1cf;}
QLineEdit, QComboBox, QComboBox QAbstractItemView, QMenu {background: #0b1524;
    border: 1px solid #344962; padding: 5px; border-radius: 4px; selection-background-color: #285980;}
QLineEdit:focus, QComboBox:focus {border-color: #63e0c3;}
QScrollArea, QScrollArea > QWidget > QWidget {background: #09111d; border: none;}
QCheckBox {padding: 4px; spacing: 8px;}
QCheckBox:hover {background: #1e324c; border-radius: 4px;}
QCheckBox::indicator {width: 13px; height: 13px; border: 1px solid #697e99; border-radius: 3px;}
QCheckBox::indicator:checked {background: #63e0c3; border: 2px solid #24575a;}
QScrollBar {background: #101c2b; border: none;}
QScrollBar:vertical {width: 10px;} QScrollBar:horizontal {height: 10px;}
QScrollBar::handle {background: #435872; border-radius: 4px; min-height: 16px; min-width: 16px;}
QScrollBar::add-line, QScrollBar::sub-line {width: 0; height: 0;}
QProgressBar {background: #16263a; text-align: center;} QProgressBar::chunk {background: #197c7b;}
QToolTip {color: #0b1321; background: #e6edf7;}
'''


def style_plot(figure, axis):
    figure.set_facecolor('#121f31')
    axis.set_facecolor('#121f31')
    axis.tick_params(colors='#a6bad1', labelsize=8, length=2)
    axis.title.set_color('#e6edf7')
    axis.yaxis.label.set_color('#a6bad1')
    for spine in axis.spines.values():
        spine.set_visible(False)
