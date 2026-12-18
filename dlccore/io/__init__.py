#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/dlccore
#
# Contributors:
# https://github.com/DeepLabCut/dlccore/graphs/contributors
#
# Licensed under GNU Lesser General Public License v3.0
#

"""Per-file I/O for DeepLabCut project files.

Paths in, typed results out.

Imports nothing from ``dlccore`` outside io and ``dlccore.config``: reading ``config.yaml`` is I/O too.
Each file kind's reader is imported from a dedicated module,
to avoid loading dependencies eagerly.
"""
