# Copyright (c) 2025 Adrián Hernández Padrón
# Licensed under the MIT License. See LICENSE file in the project root for full license information.

import sys
from PyQt5.QtWidgets import QApplication
from src.gui.main_window import FitsViewer

def main():
    app = QApplication(sys.argv)
    viewer = FitsViewer()
    viewer.show()
    if sys.argv[1:] == ['--smoke-test']:
        from PyQt5.QtCore import QTimer
        from PyQt5.QtGui import QPixmap
        from src.gui.main_window import get_resource_path
        from src.gui.dialogs.roddiertestresults import RoddierTestResultsWindow
        from src.core.iterative import reconstruct_iterative
        from src.core.psf import calculate_psf
        def verify_window():
            icons = ('pyroddier_logo', 'roddier', 'opd', 'trash', 'center', 'settings')
            ok = viewer.isVisible() and not viewer.grab().isNull() and all(
                not QPixmap(get_resource_path(f'icons/{icon}.png')).isNull() for icon in icons)
            app.exit(0 if ok else 1)
        QTimer.singleShot(200, verify_window)
    if len(sys.argv) == 2 and sys.argv[1].lower().endswith(".opd"):
        viewer.display_opd(sys.argv[1])
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
