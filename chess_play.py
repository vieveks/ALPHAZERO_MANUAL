import chess
import json
import chess.pgn

def get_chess_data(num_games = 1000):
    
    dataset = []

    with open("Abdusattorov.pgn") as pgn:
        for game_idx in range(num_games):

            game = chess.pgn.read_game(pgn)

            if game is None:
                break

            board = game.board()

            for move in game.mainline_moves():

                # Position BEFORE move
                position_fen = board.fen()

                # Move actually played
                move_uci = move.uci()

                dataset.append(
                    {
                        "position": position_fen,
                        "move": move_uci,
                    }
                )

                # Advance board
                board.push(move)

    # save it as a json file
    with open("chess_dataset.jsonl", "w") as f:
        for data in dataset:
            f.write(json.dumps(data) + "\n")
    return dataset

if __name__ == "__main__":
    get_chess_data(num_games=1000)