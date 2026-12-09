# chess_brain.py
import sys
import chess
import numpy as np

# --- ارزیابی PeSTO (جدول‌های موقعیت-مهره) ---
# مقادیر از موتور PeSTO گرفته شده‌اند
PAWN_TABLE = [
    0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5,  5, 10, 25, 25, 10,  5,  5,
    0,  0,  0, 20, 20,  0,  0,  0,
    5, -5,-10,  0,  0,-10, -5,  5,
    5, 10, 10,-20,-20, 10, 10,  5,
    0,  0,  0,  0,  0,  0,  0,  0
]
KNIGHT_TABLE = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50
]
BISHOP_TABLE = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20
]
ROOK_TABLE = [
      0,  0,  0,  0,  0,  0,  0,  0,
      5, 10, 10, 10, 10, 10, 10,  5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      0,  0,  0,  5,  5,  0,  0,  0
]
QUEEN_TABLE = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20
]
KING_TABLE = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20
]

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000
}

TABLES = {
    chess.PAWN: PAWN_TABLE,
    chess.KNIGHT: KNIGHT_TABLE,
    chess.BISHOP: BISHOP_TABLE,
    chess.ROOK: ROOK_TABLE,
    chess.QUEEN: QUEEN_TABLE,
    chess.KING: KING_TABLE
}

def evaluate(board):
    """ارزیابی موقعیت از دید سفید. مثبت = سفید بهتر."""
    if board.is_checkmate():
        return -99999 if board.turn == chess.WHITE else 99999
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    score = 0
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None:
            continue
        value = PIECE_VALUES[piece.piece_type]
        table = TABLES[piece.piece_type]
        # جدول برای سفید از بالا به پایین است، برای سیاه برعکس
        if piece.color == chess.WHITE:
            pos_value = table[square]
        else:
            pos_value = table[chess.square_mirror(square)]
        if piece.color == chess.WHITE:
            score += value + pos_value
        else:
            score -= value + pos_value
    return score

def move_order_score(board, move):
    """امتیاز برای ترتیب حرکات. بالاتر = اول بررسی شود."""
    score = 0
    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if victim and attacker:
            # MVV-LVA: قربانی با ارزش‌تر، مهاجم کم‌ارزش‌تر
            score += 10 * PIECE_VALUES[victim.piece_type] - PIECE_VALUES[attacker.piece_type]
    if move.promotion:
        score += PIECE_VALUES[move.promotion]
    return score

def quiescence(board, alpha, beta, depth=0):
    """جستجوی آرامش: فقط حرکات زدن مهره را بررسی می‌کند."""
    stand_pat = evaluate(board)
    if stand_pat >= beta:
        return beta
    if alpha < stand_pat:
        alpha = stand_pat
    if depth > 4:
        return alpha

    captures = [m for m in board.legal_moves if board.is_capture(m)]
    captures.sort(key=lambda m: move_order_score(board, m), reverse=True)
    for move in captures:
        board.push(move)
        score = -quiescence(board, -beta, -alpha, depth + 1)
        board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha

def negamax(board, depth, alpha, beta):
    """جستجوی Negamax با Alpha-Beta."""
    if depth == 0:
        return quiescence(board, alpha, beta)
    if board.is_checkmate():
        return -99999 + (10 - depth)  # مات زودتر بهتر است
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    moves = list(board.legal_moves)
    moves.sort(key=lambda m: move_order_score(board, m), reverse=True)

    for move in moves:
        board.push(move)
        score = -negamax(board, depth - 1, -beta, -alpha)
        board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha

def think(board, depth=4):
    """بهترین حرکت را با جستجوی Negamax پیدا می‌کند."""
    best_move = None
    best_score = -99999
    moves = list(board.legal_moves)
    moves.sort(key=lambda m: move_order_score(board, m), reverse=True)

    for move in moves:
        board.push(move)
        score = -negamax(board, depth - 1, -99999, 99999)
        board.pop()
        if score > best_score:
            best_score = score
            best_move = move
    return best_move

# --- لایه UCI ---
def uci_loop():
    board = chess.Board()
    while True:
        try:
            line = sys.stdin.readline().strip()
        except EOFError:
            break
        if not line:
            continue

        if line == "uci":
            print("id name SeriousBrain")
            print("id author You")
            print("uciok")
            sys.stdout.flush()
        elif line == "isready":
            print("readyok")
            sys.stdout.flush()
        elif line.startswith("position"):
            parts = line.split()
            if "startpos" in parts:
                board = chess.Board()
            elif "fen" in parts:
                fen_idx = parts.index("fen") + 1
                fen = " ".join(parts[fen_idx:fen_idx+6])
                board = chess.Board(fen)
            if "moves" in parts:
                moves_idx = parts.index("moves") + 1
                for move_str in parts[moves_idx:]:
                    board.push_uci(move_str)
        elif line.startswith("go"):
            # عمق جستجو را بر اساس زمان تنظیم می‌کنیم (ساده: عمق 4)
            depth = 4
            best = think(board, depth)
            if best:
                print(f"bestmove {best.uci()}")
            else:
                print("bestmove (none)")
            sys.stdout.flush()
        elif line == "quit":
            break

if __name__ == "__main__":
    uci_loop()
