// 3 rounds x 90 s live arena. One decision tick every 0.45 s.
//
// Strict no-leak cadence: on tick t the state is frozen, Blue's buffered input
// for t is taken, prev_blue_act (t-1) + the 7 observation tokens go to the AI
// server, and both actions resolve once the reply arrives. If the server is
// disconnected or slower than decisionTimeoutMs, Red falls back to D_BLK_HI and
// Blue to N_IDL (idle).
using System.Collections.Generic;
using UnityEngine;

namespace Nemesis.Boxing
{
    public class MatchManager : MonoBehaviour
    {
        public BoxerController blue;
        public BoxerController red;
        public PlayerInputHandler blueInput;
        public NemesisTcpClient aiClient;
        public ArenaHud hud;

        public float tickSeconds = RingStateSerializer.Cadence;
        public float decisionTimeoutMs = 80f;
        public string redStyle = BoxingStyles.Adaptive;
        public bool autoStart = true;
        public float temperature = 0.3f;

        private enum Phase { Warming, Idle, AwaitingRed, RoundBreak, MatchOver }

        private Phase _phase = Phase.Warming;
        private int _round = 1;
        private int _ticksLeft = RingStateSerializer.TicksPerRound;
        private float _tickStart;
        private float _requestStart;
        private float _phaseTimer;
        private int _pendingSeq = -1;
        private string _blueAction = "N_IDL";
        private string _lastBlue = "N_IDL";
        private string _lastRed = "N_IDL";
        private string[] _lastObs = new string[7];
        private bool _redTelegraph;
        private int _resetSeq = -1;
        private float _healthTimer;
        private bool _serverUp;
        private string _statusLine = "starting";
        private readonly System.Random _rng = new System.Random(20241);

        public int Round { get { return _round; } }
        public int Rounds { get { return RingStateSerializer.Rounds; } }
        public float SecondsLeft { get { return _ticksLeft * tickSeconds; } }
        public int TicksLeft { get { return _ticksLeft; } }
        public string RedStyle { get { return redStyle; } }
        public string LastBlueAction { get { return _lastBlue; } }
        public string LastRedAction { get { return _lastRed; } }
        public string[] LastObs { get { return _lastObs; } }
        public string StatusLine { get { return _statusLine; } }
        public bool IsMatchOver { get { return _phase == Phase.MatchOver; } }
        public string WinnerText { get; private set; }

        private void Start()
        {
            if (blue != null && red != null)
            {
                blue.Configure("blue", new Vector2(-0.9f, 0f));
                red.Configure("red", new Vector2(0.9f, 0f));
                blue.SetOpponent(red.transform);
                red.SetOpponent(blue.transform);
            }
            if (blueInput == null && blue != null) blueInput = blue.GetComponent<PlayerInputHandler>();
            if (hud != null) hud.Bind(this);
            if (autoStart) BeginMatch();
        }

        public void BeginMatch()
        {
            _round = 1;
            ResetRound();
            _phase = Phase.Idle;
            _tickStart = Time.time;
            if (aiClient != null)
            {
                aiClient.Connect();
                SendReset();
            }
        }

        public void SetStyle(string style)
        {
            if (style == redStyle) return;
            redStyle = style;
            if (aiClient != null) SendReset();
        }

        private void SendReset()
        {
            _resetSeq = aiClient.SendReset(redStyle);
            _statusLine = "reset " + redStyle;
        }

        private void ResetRound()
        {
            _ticksLeft = RingStateSerializer.TicksPerRound;
            if (blue != null) blue.State.RoundReset(-0.9f);
            if (red != null) red.State.RoundReset(0.9f);
            if (blue != null) blue.ResetVisuals();
            if (red != null) red.ResetVisuals();
            _lastBlue = "N_IDL";
            _lastRed = "N_IDL";
            _blueAction = "N_IDL";
            _lastObs = new string[7];
            _serverUp = false;
            _pendingSeq = -1;
        }

        private void Update()
        {
            if (aiClient != null)
            {
                ServerReply reply;
                while (aiClient.TryRead(out reply))
                {
                    HandleReply(reply);
                }
            }

            HandleHotkeys();

            if (_phase == Phase.Warming) return;

            if (_phase == Phase.MatchOver)
            {
                if (Input.GetKeyDown(KeyCode.R)) BeginMatch();
                return;
            }

            if (_phase == Phase.RoundBreak)
            {
                _phaseTimer -= Time.deltaTime;
                if (_phaseTimer <= 0f)
                {
                    _round++;
                    if (_round > RingStateSerializer.Rounds)
                    {
                        EndMatch();
                    }
                    else
                    {
                        ResetRound();
                        _phase = Phase.Idle;
                        _tickStart = Time.time;
                        if (aiClient != null) SendReset();
                    }
                }
                return;
            }

            if (_phase == Phase.Idle)
            {
                if (Time.time - _tickStart >= tickSeconds)
                {
                    BeginTick();
                }
                return;
            }

            if (_phase == Phase.AwaitingRed)
            {
                float elapsedMs = (Time.time - _requestStart) * 1000f;
                if (elapsedMs >= decisionTimeoutMs)
                {
                    _statusLine = "AI timeout (" + elapsedMs.ToString("F0") + " ms)";
                    ResolveTick(RingStateSerializer.FallbackRedAction);
                }
            }
        }

        private void HandleHotkeys()
        {
            if (Input.GetKeyDown(KeyCode.F1)) SetStyle(BoxingStyles.Adaptive);
            if (Input.GetKeyDown(KeyCode.F2)) SetStyle(BoxingStyles.Counter);
            if (Input.GetKeyDown(KeyCode.F3)) SetStyle(BoxingStyles.Swarmer);
            if (Input.GetKeyDown(KeyCode.F4)) SetStyle(BoxingStyles.Outboxer);
        }

        private void HandleReply(ServerReply reply)
        {
            if (reply.seq == _resetSeq)
            {
                if (reply.transportError)
                {
                    _serverUp = false;
                    _statusLine = "AI server down: " + reply.error;
                }
                else
                {
                    var parsed = NemesisTcpClient.Parse(reply.json);
                    _serverUp = parsed != null && parsed.ok;
                    _statusLine = _serverUp ? "AI ready" : "AI error: " + (parsed != null ? parsed.error : "bad json");
                }
                return;
            }

            if (reply.seq != _pendingSeq || _phase != Phase.AwaitingRed) return;

            if (reply.transportError)
            {
                _serverUp = false;
                _statusLine = "AI transport error";
                ResolveTick(RingStateSerializer.FallbackRedAction);
                return;
            }

            var response = NemesisTcpClient.Parse(reply.json);
            if (response == null || !response.ok)
            {
                _statusLine = "AI error: " + (response != null ? response.error : "bad json");
                ResolveTick(RingStateSerializer.FallbackRedAction);
                return;
            }
            _serverUp = true;
            _statusLine = "AI " + (aiClient != null ? aiClient.LastRttMs.ToString("F1") : "?") + " ms";

            string action = response.action;
            if (string.IsNullOrEmpty(action) || !BoxingVocab.IsLegalMove(action))
            {
                action = RingStateSerializer.FallbackRedAction;
            }
            ResolveTick(action);
        }

        private void BeginTick()
        {
            if (blue == null || red == null) return;

            _blueAction = blueInput != null ? blueInput.Consume() : "N_IDL";
            _lastObs = RingStateSerializer.Observe(blue.State, red.State, _round, _ticksLeft);

            if (aiClient != null && aiClient.IsConnected)
            {
                _requestStart = Time.time;
                _pendingSeq = aiClient.SendStep(_lastBlue, _lastObs, _lastObs[3], temperature);
                _phase = Phase.AwaitingRed;
            }
            else
            {
                _statusLine = "AI offline - fallback guard";
                ResolveTick(RingStateSerializer.FallbackRedAction);
            }
        }

        private void ResolveTick(string redAction)
        {
            if (blue == null || red == null) return;

            CombatResolver.FaceOff(blue.State, red.State);
            TurnEvents events = CombatResolver.Resolve(
                blue.State, red.State, _blueAction, redAction, _rng);

            _lastBlue = events.resolvedBlue;
            _lastRed = events.resolvedRed;
            _redTelegraph = !string.IsNullOrEmpty(red.State.windup);

            Animate(blue, events.resolvedBlue, events.blueStaggered, events.redStaggered);
            Animate(red, events.resolvedRed, events.redStaggered, events.blueStaggered);

            ApplyHitFeedback(events);

            _ticksLeft--;
            _tickStart = Time.time;
            _pendingSeq = -1;
            _phase = Phase.Idle;

            if (blue.State.IsDown || red.State.IsDown)
            {
                EndMatch();
                return;
            }
            if (_ticksLeft <= 0)
            {
                _phase = Phase.RoundBreak;
                _phaseTimer = 1.2f;
                _statusLine = "end of round " + _round;
            }
        }

        private void Animate(BoxerController boxer, string action, bool staggered, bool opponentStaggered)
        {
            if (boxer == null) return;
            if (staggered) action = "N_IDL";
            bool heavy = action == "A_HKR" || action == "A_UPP";
            boxer.PlayResolved(action, heavy);
        }

        private void ApplyHitFeedback(TurnEvents events)
        {
            for (int i = 0; i < events.events.Count; i++)
            {
                string[] parts = events.events[i].Split(':');
                if (parts.Length < 3) continue;
                string tag = parts[0];
                string outcome = parts[1];
                if (outcome != "hit" && outcome != "partial") continue;
                BoxerController target = tag == "blue" ? red : blue;
                if (target != null) target.RegisterHit(0f, outcome);
            }
        }

        private void EndMatch()
        {
            _phase = Phase.MatchOver;
            if (blue == null || red == null) return;
            if (blue.State.IsDown && !red.State.IsDown) WinnerText = "RED WINS BY KO";
            else if (red.State.IsDown && !blue.State.IsDown) WinnerText = "BLUE WINS BY KO";
            else if (blue.State.hp > red.State.hp) WinnerText = "BLUE WINS ON POINTS";
            else if (red.State.hp > blue.State.hp) WinnerText = "RED WINS ON POINTS";
            else WinnerText = "DRAW";
            _statusLine = WinnerText;
            if (blueInput != null) blueInput.SetEnabled(false);
        }

        public float BlueHp { get { return blue != null ? blue.State.hp : 0f; } }
        public float BlueStamina { get { return blue != null ? blue.State.stamina : 0f; } }
        public float BlueGuard { get { return blue != null ? blue.State.guard : 0f; } }
        public float RedHp { get { return red != null ? red.State.hp : 0f; } }
        public float RedStamina { get { return red != null ? red.State.stamina : 0f; } }
        public float RedGuard { get { return red != null ? red.State.guard : 0f; } }
        public bool ServerUp { get { return _serverUp; } }
        public bool RedWindup { get { return _redTelegraph; } }
    }
}
