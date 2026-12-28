import sys
from pathlib import Path

from sub_description.game import Game

game_file, sizes_file = map(Path, sys.argv[1:])
sizes = Game.from_file(game_file).sizes
sizes_file.write_text("".join(f"{name} {size}\n" for name, size in sizes.items()))
