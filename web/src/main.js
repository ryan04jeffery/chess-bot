// The game page: the board, the player's moves, and talking to the bot in its worker.
import { Chess } from "chess.js";
import { Chessboard, COLOR, FEN, INPUT_EVENT_TYPE } from "cm-chessboard/src/Chessboard.js";
import { ARROW_TYPE, Arrows } from "cm-chessboard/src/extensions/arrows/Arrows.js";
import { MARKER_TYPE, Markers } from "cm-chessboard/src/extensions/markers/Markers.js";
import { PROMOTION_DIALOG_RESULT_TYPE, PromotionDialog } from "cm-chessboard/src/extensions/promotion-dialog/PromotionDialog.js";

const ROUNDS = 400; // same on every device, and the setting the rating was measured at
const MODEL_URL = "/model/model-fp16.onnx";

const $ = (id) => document.getElementById(id);
const statusEl = $("status");
const progressEl = $("progress");
const progressFill = $("progress-fill");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const board = new Chessboard($("board"), {
  position: FEN.start,
  assetsUrl: "/cm/",
  style: { cssClass: "library", showCoordinates: true, animationDuration: reducedMotion ? 0 : 250 },
  extensions: [{ class: Markers }, { class: Arrows }, { class: PromotionDialog }],
});

let game = new Chess();
let moves = []; // the game so far, as UCI strings (the bot rebuilds the position from these)
let playerColor = "w";
let botReady = false;
let botThinking = false;
let thinkId = 0;
let lastCandidates = [];

// ---------- the bot ----------

const worker = new Worker(new URL("./bot-worker.js", import.meta.url), { type: "module" });

worker.onmessage = ({ data }) => {
  if (data.type === "ready") {
    botReady = true;
    progressEl.hidden = true;
    if (game.turn() !== playerColor) botMove();
    else setStatus("Your move.");
  } else if (data.type === "progress" && data.id === thinkId) {
    showProgress(data.done / ROUNDS);
    setStatus(`Thinking… ${data.done} of ${ROUNDS} positions`);
  } else if (data.type === "result" && data.id === thinkId) {
    botThinking = false;
    progressEl.hidden = true;
    playMove(data.move);
    showThinking(data);
    if (!finished()) {
      setStatus("Your move.");
      enableInput();
    }
  } else if (data.type === "error") {
    setStatus(`Something went wrong loading the bot: ${data.message}`);
  }
};

async function loadModel() {
  setStatus("Loading the bot (23 MB)…");
  progressEl.hidden = false;
  const res = await fetch(MODEL_URL);
  const total = Number(res.headers.get("Content-Length")) || 22_768_023;
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    showProgress(received / total);
  }
  const buffer = new Uint8Array(received);
  let offset = 0;
  for (const c of chunks) {
    buffer.set(c, offset);
    offset += c.length;
  }
  setStatus("Starting the bot…");
  worker.postMessage({ type: "init", model: buffer.buffer }, [buffer.buffer]);
}

function botMove() {
  if (!botReady || finished()) return;
  botThinking = true;
  board.disableMoveInput();
  thinkId++;
  showProgress(0);
  progressEl.hidden = false;
  setStatus("Thinking…");
  worker.postMessage({ type: "think", id: thinkId, moves, rounds: ROUNDS });
}

// ---------- the player ----------

function enableInput() {
  board.enableMoveInput(onInput, playerColor === "w" ? COLOR.white : COLOR.black);
}

function onInput(event) {
  if (event.type === INPUT_EVENT_TYPE.moveInputStarted) {
    return !botThinking && !finished() && game.turn() === playerColor &&
      game.moves({ square: event.squareFrom }).length > 0;
  }
  if (event.type === INPUT_EVENT_TYPE.validateMoveInput) {
    const legal = game.moves({ square: event.squareFrom, verbose: true }).filter((m) => m.to === event.squareTo);
    if (!legal.length) return false;
    if (legal[0].promotion) {
      board.showPromotionDialog(event.squareTo, playerColor === "w" ? COLOR.white : COLOR.black, (result) => {
        if (result.type === PROMOTION_DIALOG_RESULT_TYPE.pieceSelected) {
          playerMoved(event.squareFrom + event.squareTo + result.piece.charAt(1));
        } else {
          board.setPosition(game.fen(), true);
        }
      });
      return true;
    }
    playerMoved(event.squareFrom + event.squareTo);
    return true;
  }
  return true;
}

function playerMoved(uci) {
  playMove(uci, true);
  board.removeArrows();
  if (!finished()) {
    if (botReady) botMove();
    else setStatus("Waiting for the bot to finish loading…");
  }
}

// ---------- shared ----------

function playMove(uci, fromInput = false) {
  const move = game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] });
  moves.push(uci);
  // Redraw the full position (so castling and en passant look right). After the player's own drag,
  // wait until the board has finished handling the input.
  const fen = game.fen();
  if (fromInput) setTimeout(() => board.setPosition(fen, true));
  else board.setPosition(fen, true);
  board.removeMarkers(MARKER_TYPE.square);
  board.addMarker(MARKER_TYPE.square, move.from);
  board.addMarker(MARKER_TYPE.square, move.to);
  return move;
}

function finished() {
  if (!game.isGameOver()) return false;
  progressEl.hidden = true;
  board.disableMoveInput();
  let text = "Draw.";
  if (game.isCheckmate()) text = game.turn() === playerColor ? "Checkmate. The bot wins." : "Checkmate. You beat the bot!";
  else if (game.isStalemate()) text = "Stalemate. It's a draw.";
  else if (game.isThreefoldRepetition()) text = "Draw by repetition.";
  else if (game.isInsufficientMaterial()) text = "Draw: not enough pieces left to checkmate.";
  else text = "Draw by the 50-move rule.";
  setStatus(text);
  $("game-over").hidden = false;
  return true;
}

function setStatus(text) {
  statusEl.textContent = text;
}

function showProgress(fraction) {
  progressFill.style.transform = `scaleX(${Math.min(1, fraction)})`;
}

function describe(value) {
  if (value > 0.6) return "It thinks it's winning.";
  if (value > 0.2) return "It thinks it's better.";
  if (value > -0.2) return "It thinks the game is about even.";
  if (value > -0.6) return "It thinks you're better.";
  return "It thinks you're winning.";
}

function showThinking({ value, candidates, total }) {
  // value is the bot's expected result, -1 (loss) to +1 (win). The bar shows White's share.
  const white = playerColor === "w" ? -value : value;
  $("eval-white").style.transform = `scaleY(${(white + 1) / 2})`;
  $("eval-text").textContent = describe(value);

  // Name the candidates in normal chess notation, from the position before the bot moved.
  const before = new Chess();
  for (const u of moves.slice(0, -1)) before.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] });
  const list = $("candidates");
  list.textContent = "";
  lastCandidates = candidates.map((c) => {
    const san = before.move({ from: c.uci.slice(0, 2), to: c.uci.slice(2, 4), promotion: c.uci[4] }).san;
    before.undo();
    const li = document.createElement("li");
    const share = Math.round((100 * c.visits) / total);
    li.innerHTML = `<span class="san"></span><span class="share"></span>`;
    li.querySelector(".san").textContent = san;
    li.querySelector(".share").textContent = `${share}% of its thinking`;
    if (c.uci === moves[moves.length - 1]) li.classList.add("played");
    list.appendChild(li);
    return c;
  });
  drawArrows();
}

function drawArrows() {
  board.removeArrows();
  if (!$("show-arrows").checked) return;
  lastCandidates.forEach((c, i) =>
    board.addArrow(i === 0 ? ARROW_TYPE.default : ARROW_TYPE.secondary, c.uci.slice(0, 2), c.uci.slice(2, 4)),
  );
}

function newGame(color) {
  playerColor = color === "random" ? (Math.random() < 0.5 ? "w" : "b") : color;
  $("game-over").hidden = true;
  thinkId++; // ignore any answer still coming for the old game
  botThinking = false;
  game = new Chess();
  moves = [];
  lastCandidates = [];
  board.removeArrows();
  board.removeMarkers();
  board.setOrientation(playerColor === "w" ? COLOR.white : COLOR.black);
  board.setPosition(FEN.start, true);
  $("eval-white").style.transform = "scaleY(0.5)";
  $("eval-text").textContent = "It hasn't moved yet.";
  $("candidates").textContent = "";
  if (!botReady) {
    setStatus("Loading the bot…");
    if (playerColor === "w") enableInput();
    return;
  }
  if (playerColor === "w") {
    setStatus("Your move.");
    enableInput();
  } else {
    botMove();
  }
}

// ---------- page ----------

document.querySelectorAll("[data-color]").forEach((b) => b.addEventListener("click", () => newGame(b.dataset.color)));
$("show-arrows").addEventListener("change", drawArrows);
$("play-again").addEventListener("click", () => newGame(playerColor));
$("switch-sides").addEventListener("click", () => newGame(playerColor === "w" ? "b" : "w"));

const explainer = $("explainer");
$("open-explainer").addEventListener("click", () => explainer.showModal());
if (!localStorage.getItem("seen-explainer")) {
  explainer.showModal();
  localStorage.setItem("seen-explainer", "1");
}

$("eval-white").style.transform = "scaleY(0.5)";
enableInput();
loadModel().catch((e) => setStatus(`Couldn't download the bot: ${e.message}`));
