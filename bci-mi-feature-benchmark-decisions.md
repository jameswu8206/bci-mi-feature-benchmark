# bci-mi-feature-benchmark — Decisions / Trade-offs / Failures

> 來源：`jameswu8206/bci-mi-feature-benchmark` README、`docs/METHODOLOGY.md`、`docs/TRACEABILITY.md`、`docs/RUNBOOK.md`。NYCU Brain & AI Tech Lab，5 位受試者、600 epochs、1000 Hz、29 通道。

## Band power 為什麼贏 CSP / FBCSP

Strict nested、Left vs Right、Condition A 的 Macro-F1：band power 0.582（within-subject）/ 0.525（inter-subject, LOPO）；CSP 0.559 / 0.458；FBCSP 0.538 / 0.478；integrated 7-family 0.541 / 0.483。README 的解釋是：每類 80 個 training epochs 下，CSP / FBCSP 沒有幫助，簡單的 sensorimotor band power 最穩。我的判斷是：資料小時，學出來的 spatial filter 比固定生理頻帶更不穩，複雜方法沒有免費優勢。

## SBS 為什麼沒幫助

SBS（Condition C）沒有讓 untouched test 變好：7-family within-subject 是 0.530，對照全部特徵的 0.541。我沒有把 selection score 當泛化證據；SBS 只在 training 內做，tie 時取最小 subset、再以穩定順序決定。選得更少，不等於學得更好。

## Left vs Right 為什麼接近 chance

多數受試者接近 chance，只有一位（S2）within-subject 到 0.74；Rest vs MI 則容易得多，早期 V3 分析約 0.9。這是 honest negative result，不是 decoder 不夠努力：貢獻是可重現、經過 leakage audit 的流程，而不是高準確率數字。

## Cue 不能當 baseline，ERD/ERS 為什麼關掉

每 trial 是 4 s cue 接 4 s motor imagery，cue 不是分類類別。4 s cue 不能假設是中性 baseline，它可能包含視覺處理、側化注意力與動作準備；initial Rest 是不同情境，也不能默默拿來當 trial baseline。ERD/ERS 因此維持 disabled，除非 timing audit 找到可辯護的中性 pre-cue 區間。

## Strict nested 是為了驗證，不是為了好看

Scaling、CSP / FBCSP filter、超參數與 SBS 都只能在 outer-training fold 內 fit，outer test 在此之前完全不碰。Strict nested 與 relaxed 的平均在這裡相近（0.559 vs 0.552），但 protocol 的目的就是讓「有沒有樂觀偏差」可以被檢查，而不是被宣稱。
