// 3 rounds x 90 s live arena. One decision tick every 0.45 s.
//
// Each decision sends the previous Blue token and seven observations. The
// current input stays local until the timed response window closes. If Red
// is offline, Blue remains playable against the fallback guard.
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
        public ImpactVfxController vfx;
        public BoxingAudioController audioController;
        public BoxerCameraController cameraController;

        public float tickSeconds = RingStateSerializer.Cadence;
        public float decisionTimeoutMs = 220f;
        public string redStyle = BoxingStyles.Adaptive;
        public bool autoStart = true;
        public float temperature = 0.3f;

        private enum Phase { Warming, Idle, AwaitingRed, Response, RoundBreak, MatchOver }

        private Phase _phase = Phase.Warming;
        private int _round = 1;
        private int _ticksLeft = RingStateSerializer.TicksPerRound;
        private float _tickStart;
        private float _requestStart;
        private float _phaseTimer;
        private float retryAt;
        private int _pendingSeq = -1;
        private string _blueAction = "N_IDL";
        private string _lastBlue = "N_IDL";
        private string _lastRed = "N_IDL";
        private string[] _lastObs = new string[7];
        private bool _redTelegraph;
        private int _resetSeq = -1;
        private readonly MovementTokenQuantizer movement = new MovementTokenQuantizer();
        private string incoming;
        private float responseAt;
        private const float DefenseSeconds = 0.19f;
        private bool _serverUp;
        private string _statusLine = "starting";
        private readonly System.Random _rng = new System.Random(20241);

        // Phase 5: post-battle adaptive learning.
        private readonly BoutRecorder _recorder = new BoutRecorder();
        private int _turnCounter;
        private string _lastBoutPath = "";
        private string _adaptStatus = "";
        private int _adaptVersion;
        private float _adaptTotalSeconds;
        private int _adaptTurnsRelabeled;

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
        public string LastBoutPath { get { return _lastBoutPath; } }
        public string AdaptStatus { get { return _adaptStatus; } }
        public bool AdaptRunning { get { return aiClient != null && aiClient.AdaptRunning; } }
        public int AdaptVersion { get { return _adaptVersion; } }
        public float AdaptTotalSeconds { get { return _adaptTotalSeconds; } }
        public int AdaptTurnsRelabeled { get { return _adaptTurnsRelabeled; } }

        private void Start()
        {
            decisionTimeoutMs = NemesisLaunchConfig.DecisionTimeoutMs;
            if (blue != null && red != null)
            {
                blue.Configure("blue", new Vector2(-0.9f, 0f));
                red.Configure("red", new Vector2(0.9f, 0f));
                blue.SetOpponent(red.transform);
                red.SetOpponent(blue.transform);
            }
            if (blueInput == null && blue != null) blueInput = blue.GetComponent<PlayerInputHandler>();
            if (vfx == null) vfx = FindAnyObjectByType<ImpactVfxController>();
            if (audioController == null) audioController = FindAnyObjectByType<BoxingAudioController>();
            if (cameraController == null) cameraController = FindAnyObjectByType<BoxerCameraController>();
            if (hud != null) hud.Bind(this);
            if (autoStart) BeginMatch();
        }

        public void BeginMatch()
        {
            _round = 1;
            Cursor.visible = false;
            Cursor.lockState = CursorLockMode.Locked;
            StopAllCoroutines();
            Time.timeScale = 1f;
            _turnCounter = 0;
            Phase7Score.Reset();
            blue.State.FullReset();
            red.State.FullReset();
            retryAt = 0;
            if (blueInput != null) blueInput.SetEnabled(true);
            _recorder.Begin(redStyle);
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
            fromBlue = fromRed = default;
            blueRecoverAt = redRecoverAt = 0f;
            _ticksLeft = RingStateSerializer.TicksPerRound;
            movement.Consume("N_IDL");
            if (blueInput != null) blueInput.Clear();
            if (blue != null) blue.State.RoundReset(-0.9f);
            if (red != null) red.State.RoundReset(0.9f);
            if (blue != null) blue.ResetVisuals();
            if (red != null) red.ResetVisuals();
            if (vfx != null) vfx.ResetVfx();
            if (audioController != null) audioController.PlayBell();
            _redTelegraph = false;
            _lastBlue = "N_IDL";
            _lastRed = "N_IDL";
            _blueAction = "N_IDL";
            _lastObs = new string[7];
            _serverUp = false;
            _pendingSeq = -1;
        }

        private void AdvanceFootwork()
        {
            Vector2 start = blue.State.pos;
            Vector2 axis = (red.State.pos - start).normalized;
            if (axis == Vector2.zero) axis = Vector2.right;
            Vector2 input = Vector2.zero;
            if (blueInput != null && blueInput.inputEnabled && Time.time >= blueRecoverAt)
                input = Vector2.ClampMagnitude(new Vector2(
                    (Input.GetKey(KeyCode.D) ? 1 : 0) - (Input.GetKey(KeyCode.A) ? 1 : 0),
                    (Input.GetKey(KeyCode.W) ? 1 : 0) - (Input.GetKey(KeyCode.S) ? 1 : 0)), 1f);
            if (PlayerSmoke.Orbit) input = Vector2.left;
            blue.Advance(input, axis, Time.deltaTime);
            red.Advance(Vector2.zero, -axis, Time.time < redRecoverAt ? 0f : Time.deltaTime);
            Vector2 gap = red.State.pos - blue.State.pos;
            if (gap.sqrMagnitude < 0.65f * 0.65f)
            {
                Vector2 offset = (gap.sqrMagnitude < 0.00001f ? axis : gap.normalized) * 0.325f;
                Vector2 center = (blue.State.pos + red.State.pos) * 0.5f;
                float x = RingGeometry.Clamp - Mathf.Abs(offset.x);
                float y = RingGeometry.Clamp - Mathf.Abs(offset.y);
                center = new Vector2(Mathf.Clamp(center.x, -x, x), Mathf.Clamp(center.y, -y, y));
                blue.State.pos = center - offset;
                red.State.pos = center + offset;
            }
            blue.State.lastVel = blue.State.pos - start;
            movement.Add(blue.State.lastVel, axis);
        }

        private void Update()
        {
            if (Time.timeScale == 0f) return;
            DispatchContact(ref fromBlue, red, true);
            DispatchContact(ref fromRed, blue, false);
            if (_phase == Phase.Idle || _phase == Phase.AwaitingRed || _phase == Phase.Response)
                AdvanceFootwork();
            if (aiClient != null)
            {
                ServerReply reply;
                while (aiClient.TryRead(out reply))
                {
                    HandleReply(reply);
                }
                ServerReply adaptReply;
                while (aiClient.TryReadAdapt(out adaptReply))
                {
                    HandleAdaptReply(adaptReply);
                }
            }

            HandleHotkeys();
            if (_phase == Phase.Response)
            {
                if (Time.time >= responseAt) ResolveTick(incoming);
                return;
            }

            if (_phase == Phase.Warming) return;

            if (_phase == Phase.MatchOver)
            {
                if (!AdaptRunning && Input.GetKeyDown(KeyCode.R)) BeginMatch();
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
                        _round = RingStateSerializer.Rounds;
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
                    PrepareTick(RingStateSerializer.FallbackRedAction);
                }
            }
        }

        private void HandleHotkeys()
        {
            if (Input.GetKeyDown(KeyCode.F1)) SetStyle(BoxingStyles.Adaptive);
            if (Input.GetKeyDown(KeyCode.F2)) SetStyle(BoxingStyles.Counter);
            if (Input.GetKeyDown(KeyCode.F3)) SetStyle(BoxingStyles.Swarmer);
            if (Input.GetKeyDown(KeyCode.F4)) SetStyle(BoxingStyles.Outboxer);
            if (Input.GetKeyDown(KeyCode.F9)) TriggerAdapt();
        }

        /// <summary>
        /// Start the post-battle adaptation of the last recorded bout.
        ///
        /// The request is sent on the client's dedicated background socket, so
        /// the Unity main thread keeps running while the server reloads the
        /// model.
        /// </summary>
        public void TriggerAdapt()
        {
            if (aiClient == null)
            {
                _adaptStatus = "Adapt failed: no AI link";
                return;
            }
            if (string.IsNullOrEmpty(_lastBoutPath))
            {
                _adaptStatus = "Adapt failed: no recorded bout";
                return;
            }
            if (aiClient.AdaptRunning)
            {
                _adaptStatus = "Adapting...";
                return;
            }
            if (aiClient.SendAdapt(_lastBoutPath))
            {
                _adaptStatus = "Adapting...";
            }
            else
            {
                _adaptStatus = "Adapt failed: request rejected";
            }
        }

        private void HandleAdaptReply(ServerReply reply)
        {
            if (reply.transportError)
            {
                _adaptStatus = "Adapt failed: " + reply.error;
                return;
            }
            var response = NemesisTcpClient.Parse(reply.json);
            if (response == null || !response.ok)
            {
                _adaptStatus = "Adapt failed: " + (response != null ? response.error : "bad json");
                return;
            }
            _adaptVersion = response.version;
            _adaptTotalSeconds = response.total_s;
            _adaptTurnsRelabeled = response.turns_relabeled;
            float aiMs = response.warmup_ms > 0f
                ? response.warmup_ms
                : (aiClient != null ? aiClient.LastRttMs : 0f);
            _adaptStatus = "Adapted v" + response.version + " ready | warmup "
                + aiMs.ToString("F1") + " ms";
            // A new model is loaded, so the fight session must start clean.
            SendReset();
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
                PrepareTick(RingStateSerializer.FallbackRedAction);
                return;
            }

            var response = NemesisTcpClient.Parse(reply.json);
            if (response == null || !response.ok)
            {
                _statusLine = "AI error: " + (response != null ? response.error : "bad json");
                PrepareTick(RingStateSerializer.FallbackRedAction);
                return;
            }
            retryAt = 0;
            _serverUp = true;
            _statusLine = "AI " + (aiClient != null ? aiClient.LastRttMs.ToString("F1") : "?") + " ms";

            string action = response.action;
            if (string.IsNullOrEmpty(action) || !BoxingVocab.IsLegalMove(action))
            {
                action = RingStateSerializer.FallbackRedAction;
            }
            PrepareTick(action);
        }

        private void BeginTick()
        {
            if (blue == null || red == null) return;

            _tickStart = Time.time;
            _lastObs = RingStateSerializer.Observe(blue.State, red.State, _round, _ticksLeft);

            if (aiClient != null && Time.time >= retryAt)
            {
                _requestStart = Time.time;
                if (!aiClient.IsConnected) retryAt = Time.time + 3f;
                _pendingSeq = aiClient.SendStep(_lastBlue, _lastObs, _lastObs[3], temperature);
                _phase = Phase.AwaitingRed;
            }
            else
            {
                _statusLine = "AI offline - fallback guard";
                PrepareTick(RingStateSerializer.FallbackRedAction);
            }
        }

        private void PrepareTick(string action)
        {
            incoming = action;
            _phase = Phase.Response;
            float fastAt = _tickStart + DefenseSeconds + 0.08f;
            float reactAt = Time.time + 0.14f;
            float maxAt = _tickStart + Mathf.Max(0.27f, tickSeconds - 0.03f);
            responseAt = Mathf.Min(maxAt, Mathf.Max(fastAt, reactAt));
            float defenseWindow = Mathf.Min(DefenseSeconds, Mathf.Max(0.12f, responseAt - Time.time));
            string attack = red.State.windup ?? action;
            bool pending = red.State.windup == null && (attack == "A_HKR" || attack == "A_UPP")
                && red.State.counterKind == null && !BoxingActions.IsChainPrefix(red.State.chainSeq);
            if (!pending && IsStrike(attack) && red.State.stagger == 0 && blueInput != null)
                blueInput.OpenDefense(attack, defenseWindow);
        }

        private void ResolveTick(string redAction)
        {
            if (blue == null || red == null) return;

            float blueHpBefore = blue.State.hp;
            float redHpBefore = red.State.hp;

            fromBlue = fromRed = default;
            _blueAction = movement.Consume(PlayerSmoke.Hook ? "A_HKL" : blueInput != null ? blueInput.Consume() : "N_IDL");
            Vector2 bStart = blue.State.pos, rStart = red.State.pos;
            TurnEvents events = CombatResolver.Resolve(
                blue.State, red.State, _blueAction, redAction, _rng, blueInput);
            blue.QueueStep(bStart, tickSeconds, events.resolvedBlue);
            red.QueueStep(rStart, tickSeconds, events.resolvedRed);
            Phase7Score.Record(_round, events, redHpBefore - red.State.hp, blueHpBefore - blue.State.hp);

            _lastBlue = events.resolvedBlue;
            _lastRed = events.resolvedRed;
            LimitStagger(blue.State);
            LimitStagger(red.State);
            _redTelegraph = !string.IsNullOrEmpty(red.State.windup);

            Animate(blue, events.resolvedBlue, events.blueStaggered, events.redStaggered);
            Animate(red, events.resolvedRed, events.redStaggered, events.blueStaggered);

            if (cameraController != null) cameraController.OnAction(events.resolvedBlue);
            if (vfx != null && _redTelegraph && red != null)
            {
                vfx.ShowTelegraph(red.transform.position + Vector3.up * 1.45f, 0.42f);
            }
            if (audioController != null && ((IsStrike(events.resolvedBlue) && blue.State.windup == null)
                || (IsStrike(events.resolvedRed) && red.State.windup == null)))
            {
                audioController.PlayWhoosh();
            }

            ApplyHitFeedback(events);

            RecordTurn(events, blueHpBefore, redHpBefore);

            _ticksLeft--;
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

        /// <summary>
        /// Append the resolved turn to the bout log.
        ///
        /// The observation tokens are the ones that were *sent* to the AI, so
        /// the log keeps the simulator's no-leak order (RED_ACT before
        /// BLUE_ACT). Damage is the HP delta of this turn only.
        /// </summary>
        private void RecordTurn(TurnEvents events, float blueHpBefore, float redHpBefore)
        {
            bool guardBroken = false;
            for (int i = 0; i < events.events.Count; i++)
            {
                if (events.events[i].StartsWith("guard_break:red"))
                {
                    guardBroken = true;
                    break;
                }
            }
            string staminaGated = (_lastObs != null && _lastObs.Length == 7 && _lastObs[3] == "RS_LOW")
                ? "RS_LOW"
                : "";
            _recorder.RecordTurn(
                _turnCounter,
                _round,
                _lastObs,
                events.resolvedRed,
                events.resolvedBlue,
                redHpBefore - red.State.hp,
                blueHpBefore - blue.State.hp,
                guardBroken,
                staminaGated);
            _turnCounter++;
        }

        private void Animate(BoxerController boxer, string action, bool staggered, bool opponentStaggered)
        {
            if (boxer == null) return;
            if (staggered) action = "N_IDL";
            bool heavy = action == "A_HKR" || action == "A_UPP";
            boxer.PlayResolved(action, heavy && boxer.State.windup != null);
        }

        private static bool IsStrike(string action)
        {
            return action == "A_JAB" || action == "A_CRS" || action == "A_HKL"
                || action == "A_HKR" || action == "A_UPP" || action == "A_BDY";
        }

        // One contact per attacker per turn. Never replay an old hit after a
        // hitch, a reset, or the start of a different punch.
        private struct Contact
        {
            public string action, outcome;
            public float due, expires;
            public bool master;
        }

        private Contact fromBlue, fromRed;
        private float blueRecoverAt, redRecoverAt;

        private static void LimitStagger(BoxerState fighter)
        {
            if (fighter.stagger <= 0) return;
            fighter.stagger = 1;
            fighter.windup = null;
        }

        private void ApplyHitFeedback(TurnEvents events)
        {
            for (int i = 0; i < events.events.Count; i++)
            {
                string[] parts = events.events[i].Split(':');
                if (parts.Length < 3) continue;
                string tag = parts[0];
                string outcome = parts[1];

                bool targetIsRed = tag == "blue";
                if (outcome != "block" && outcome != "hit" && outcome != "partial") continue;
                string action = targetIsRed ? events.resolvedBlue : events.resolvedRed;
                // Lead peak extension slightly so contact reads during the punch
                // even on a slower frame. Resolve each contact only once.
                float lead = action switch
                {
                    "A_JAB" => .085f, "A_UPP" => .19f, "A_BDY" => .17f,
                    "A_CRS" => .145f, _ => .15f
                };
                var contact = new Contact
                {
                    action = action, outcome = outcome, master = targetIsRed && events.masterCounter,
                    due = Time.time + lead, expires = Time.time + lead + .10f
                };
                if (targetIsRed) fromBlue = contact;
                else fromRed = contact;
            }
        }

        private void DispatchContact(ref Contact pending, BoxerController target, bool targetIsRed)
        {
            if (pending.action == null || Time.time < pending.due) return;
            Contact hit = pending;
            pending = default;
            if (target == null || Time.time > hit.expires) return;
            string action = hit.action, outcome = hit.outcome;
            float height = action == "A_BDY" ? 1.04f : 1.48f;
            Vector3 hitPos = target.transform.position + Vector3.up * height + target.transform.forward * .16f;
            if (outcome == "block")
            {
                if (vfx != null) vfx.SpawnGuardFlash(hitPos);
                if (audioController != null) audioController.PlayBlock();
                return;
            }
            bool heavy = action == "A_HKR" || action == "A_UPP";
            float force = (heavy ? 1f : action == "A_JAB" ? .48f : .72f) * (outcome == "partial" ? .5f : 1f);
            float recoverAt = Time.time + .12f * force;
            if (targetIsRed) redRecoverAt = recoverAt;
            else blueRecoverAt = recoverAt;
            if (!target.State.IsDown) target.RegisterHit(force, outcome);
            if (vfx != null && (targetIsRed || cameraController == null || !cameraController.IsFpp))
                vfx.SpawnHitSparks(hitPos, targetIsRed, heavy);
            if (audioController != null) audioController.PlayHit(heavy);
            if (cameraController != null)
            {
                if (targetIsRed) cameraController.AddShake(.038f * force);
                else
                {
                    cameraController.AddRecoil(5f * force);
                    if (vfx != null) vfx.TriggerDamageFlash(.65f * force);
                }
            }
            if (hit.master) StartCoroutine(HitStop());
        }
        private System.Collections.IEnumerator HitStop()
        {
            Time.timeScale = 0.08f;
            yield return new WaitForSecondsRealtime(0.075f);
            if (Mathf.Approximately(Time.timeScale, 0.08f)) Time.timeScale = 1f;
        }

        private void EndMatch()
        {
            _phase = Phase.MatchOver;
            if (blue == null || red == null) return;
            string winner = "draw";
            if (blue.State.IsDown && !red.State.IsDown) WinnerText = "RED WINS BY KO";
            else if (red.State.IsDown && !blue.State.IsDown) WinnerText = "BLUE WINS BY KO";
            else if (blue.State.hp > red.State.hp) WinnerText = "BLUE WINS ON POINTS";
            else if (red.State.hp > blue.State.hp) WinnerText = "RED WINS ON POINTS";
            else WinnerText = "DRAW";
            if (WinnerText.StartsWith("RED")) winner = "red";
            else if (WinnerText.StartsWith("BLUE")) winner = "blue";
            _statusLine = WinnerText;
            if (blueInput != null) blueInput.SetEnabled(false);

            // Phase 5: persist the bout so the relabeler can pick it up.
            _lastBoutPath = _recorder.Write(winner, _round);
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
