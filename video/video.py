# video.py
from manim import *
import random
random.seed(42)

# ---------- Helper: bar-chart vector ----------
class BarVector(VGroup):
    def __init__(self, values, width=3.0, height=1.0, bar_gap=0.06, **kwargs):
        super().__init__(**kwargs)
        if not values:
            raise ValueError("BarVector requires at least one value.")
        self.values = values
        n = len(values)
        bar_width = (width - (n - 1) * bar_gap) / n
        max_abs = max(1e-6, max(abs(v) for v in values))

        bars = []
        x0 = -width / 2 + bar_width / 2
        for i, v in enumerate(values):
            h = (abs(v) / max_abs) * height
            r = Rectangle(width=bar_width, height=h).set_stroke(width=1)
            r.set_fill(BLUE_E, 0.9)
            r.move_to([x0 + i * (bar_width + bar_gap), h / 2, 0])
            bars.append(r)

        group = VGroup(*bars)
        baseline = Line(LEFT * (width / 2), RIGHT * (width / 2), stroke_width=2).set_color(GRAY_B)
        self.add(baseline, group)
        self.set(width=width)

    @staticmethod
    def average(vectors):
        n = len(vectors[0].values)
        vals = [0.0] * n
        for v in vectors:
            for i in range(n):
                vals[i] += v.values[i]
        vals = [x / len(vectors) for x in vals]
        out = BarVector(vals); out.set_color(GREEN_E); return out

    @staticmethod
    def weighted_average(vectors, weights):
        n = len(vectors[0].values); tot = sum(weights)
        vals = [0.0] * n
        for v, w in zip(vectors, weights):
            for i in range(n):
                vals[i] += (w / tot) * v.values[i]
        out = BarVector(vals); out.set_color(PURPLE_E); return out

    @staticmethod
    def elementwise_max(vectors):
        n = len(vectors[0].values)
        vals = [-1e9] * n
        for v in vectors:
            for i in range(n):
                vals[i] = max(vals[i], v.values[i])
        out = BarVector(vals); out.set_color(ORANGE); return out


class SetEmbeddingDemo(Scene):
    def construct(self):
        # ---------- Fixed anchors (absolute coordinates) ----------
        LEFT_X   = -5.4   # tweets / embeddings left column center x
        CENTER_X =  0.0   # BERT / pooled center x
        RIGHT_X  =  5.4   # initial embeddings / classifier right column x
        ROW_Y    =  0.3   # slight vertical offset for nicer framing

        # ---------- Title ----------
        title = Text("3. Methodology", weight=BOLD)
        title.scale(0.9).to_edge(UP)
        self.play(FadeIn(title, shift=DOWN))
        self.wait(1.5)

        # ---------- Left column: tweets ----------
        tweets_text = ["That’s awful!", "I hate this", "Be kind to others", "Report that account", "Ugh, not again"]
        tweet_rows = VGroup()
        for t in tweets_text:
            box = RoundedRectangle(corner_radius=0.15, width=2.2, height=0.8).set_fill(GRAY_E, 0.15).set_stroke(GRAY_C, 1)
            lbl = Text(t, font_size=28).scale(0.5).move_to(box.get_center())
            tweet_rows.add(VGroup(box, lbl))
        tweet_rows.arrange(DOWN, buff=0.22)
        left_panel = SurroundingRectangle(tweet_rows, corner_radius=0.2).set_stroke(GRAY_C, 1)
        left = VGroup(left_panel, tweet_rows).scale(0.95)
        left.move_to([-4.8, -0.8, 0])

        left_title = Text("Individual messages", font_size=28)
        left_title.next_to(left, UP, buff=0.25)
        self.play(FadeIn(left, shift=RIGHT), FadeIn(left_title, shift=RIGHT))

        # ---------- Center: encoder ----------
        encoder_box  = Rectangle(width=1.8, height=1.0).set_stroke(WHITE, 2)
        encoder_text = Text("BERT", font_size=28).move_to(encoder_box.get_center())
        encoder      = VGroup(encoder_box, encoder_text)
        encoder.move_to([-2.0, -0.8, 0])

        # ---------- Right column: embeddings (bars) ----------
        D = 10
        tweet_embeddings = [BarVector([random.uniform(-1, 1) for _ in range(D)]).scale(0.55)
                            for _ in range(len(tweets_text))]
        embed_group = VGroup(*tweet_embeddings).arrange(DOWN, buff=0.30)
        right_panel = SurroundingRectangle(embed_group, corner_radius=0.2).set_stroke(GRAY_C, 1)
        right = VGroup(right_panel, embed_group).scale(0.95)
        right.move_to([0.8, -0.8, 0])

        # ---------- Straight arrows with small tips ----------
        TIP = 0.12
        arrows_in = VGroup(*[
            Arrow(row[0].get_right() + RIGHT * 0.02,
                  encoder_box.get_left() + LEFT * 0.02,
                  buff=0.00, tip_length=TIP, stroke_width=3)
            for row in tweet_rows
        ])
        arrows_out = VGroup(*[
            Arrow(encoder_box.get_right() + RIGHT * 0.02,
                  e.get_left() + LEFT * 0.02,
                  buff=0.00, tip_length=TIP, stroke_width=3)
            for e in tweet_embeddings
        ])

        # ---------- Animate first phase ----------
        self.play(FadeIn(encoder, shift=UP),
                  LaggedStart(*[Create(a) for a in arrows_in], lag_ratio=0.08), run_time=1.2)
        self.play(LaggedStart(*[FadeIn(e, shift=LEFT * 0.2) for e in tweet_embeddings], lag_ratio=0.08), run_time=1.2)
        self.play(LaggedStart(*[Create(a) for a in arrows_out], lag_ratio=0.08, run_time=1.2),
                  FadeIn(right_panel))

        # ---------- Two-line noisy caption (stays on screen) ----------
        noisy_lines = VGroup(
            Text("Too noisy", font_size=34, color=RED_E),
            Text("at the individual level", font_size=30)
        ).arrange(DOWN, buff=0.06)
        noisy_lines.move_to([0.8, -3.3, 0])
        self.play(Write(noisy_lines))
        self.wait(1.5)


        # ---------- Pooling caption ----------
        pooling_caption = Text("Pool embeddings", weight=BOLD).scale(0.7)
        pooling_caption.move_to([4.8, 0.8, 0])
        self.play(FadeIn(pooling_caption))

        # ---------- Pooled embedding ----------
        pooled_box   = Rectangle(width=3.6, height=1.3).set_stroke(GRAY_C, 1)
        pooled_label = Text("Set Embedding", font_size=28)
        pooled       = VGroup(pooled_box, pooled_label).arrange(DOWN, buff=0.15)
        pooled.move_to([4.8, -0.8, 0])
        self.play(FadeIn(pooled))

        # mean
        mean_tag = Text("Mean Pooling", font_size=26).next_to(pooled, DOWN, buff=0.15)
        mean_vec = BarVector.average(tweet_embeddings).move_to(pooled_box.get_center())
        self.play(FadeIn(mean_tag),
                  TransformFromCopy(VGroup(*tweet_embeddings), mean_vec, path_arc=0.5),
                  run_time=1.5)
        self.wait(0.25)

        # attention
        self.play(FadeOut(mean_tag))
        attn_tag = Text("Attention Pooling", font_size=26).next_to(pooled, DOWN, buff=0.15)
        highlights = VGroup(
            SurroundingRectangle(tweet_embeddings[1], color=YELLOW, buff=0.08, stroke_width=3),
            SurroundingRectangle(tweet_embeddings[3], color=YELLOW, buff=0.08, stroke_width=3),
        )
        weights  = [0.5, 1.8, 0.6, 1.6, 0.5]
        attn_vec = BarVector.weighted_average(tweet_embeddings, weights).move_to(pooled_box.get_center())
        self.play(FadeIn(attn_tag), Create(highlights), ReplacementTransform(mean_vec, attn_vec), run_time=2.0)
        self.wait(0.25)
        self.play(FadeOut(highlights), FadeOut(attn_tag))

        # max
        max_tag = Text("Max Pooling", font_size=26).next_to(pooled, DOWN, buff=0.15)
        max_vec = BarVector.elementwise_max(tweet_embeddings).move_to(pooled_box.get_center())
        self.play(FadeIn(max_tag), ReplacementTransform(attn_vec, max_vec), run_time=1.0)
        self.wait(0.3)

        self.play(FadeOut(max_tag), run_time=0.3)

        # Collect what should disappear (guard arrows in case they were already faded)
        to_clear = VGroup(
            left, left_title,           # tweet list + its label
            encoder,                    # BERT block
            right,                      # all individual tweet embeddings (bars + panel)
            pooling_caption,            # "Pool embeddings" caption
            noisy_lines if 'noisy_lines' in locals() else VGroup(),
        )

        # If arrow groups still exist on screen, fade them too
        extra_anims = []
        if 'arrows_in' in locals():
            extra_anims.append(FadeOut(arrows_in))
        if 'arrows_out' in locals():
            extra_anims.append(FadeOut(arrows_out))

        self.play(FadeOut(to_clear), *extra_anims, run_time=0.6)
        self.remove(arrows_in if 'arrows_in' in locals() else VGroup(),
                    arrows_out if 'arrows_out' in locals() else VGroup())

        # Move both the pooled box/label and its bars to the left
        self.play(
            pooled.animate.move_to([-4.8, -0.8, 0]),
            max_vec.animate.move_to([-4.8, -0.6, 0]),
            run_time=0.8
        )
        self.wait(2)


        # final_note = Text("Final Set Embedding (to classifier + contrastive losses)", font_size=26)
        # final_note.next_to(max_vec, UP, buff=0.2)
        # self.play(FadeIn(final_note), Indicate(max_vec))
        # self.wait(0.25)

        # --- CLASSIFIER + OUTPUT -----------------------------------------

        # 1) Classifier block on the right
        clf_box  = RoundedRectangle(corner_radius=0.15, width=2.6, height=1.1).set_stroke(WHITE, 2)
        clf_text = Text("MLP Classifier", font_size=26).move_to(clf_box.get_center())
        clf      = VGroup(clf_box, clf_text).move_to([-0.2, -0.55, 0])

        # Arrow from set embedding to classifier
        arrow_to_clf = Arrow(pooled_box.get_right(), clf_box.get_left(), buff=0.12, stroke_width=3)
        self.play(Create(arrow_to_clf), FadeIn(clf), run_time=0.8)

        # 2) "Logits → Softmax" label between clf and probs
        
        output_lbl = Text("Output", font_size=26).move_to([3.8, 0.6, 0])
        softmax_lbl = MathTex(r"\text{logits} \;\to\; \text{softmax}").scale(0.7)
        softmax_lbl.move_to([3.8, 0.2, 0])
        arrow_to_out = Arrow(clf_box.get_right(), softmax_lbl.get_left(), buff=0.12, stroke_width=3)
        self.play(Create(arrow_to_out), FadeIn(output_lbl), FadeIn(softmax_lbl), run_time=0.5)

        # 3) Probability bars to the far right
        probs = [0.22, 0.7, 0.08]   # example probs: [hate, offensive, neutral]
        bars  = VGroup(); bw = 0.28; gap = 0.18; max_h = 1.2
        for i, p in enumerate(probs):
            r = Rectangle(width=bw, height=max_h*p).set_fill(GREEN_E, 0.9).set_stroke(width=1)
            r.move_to([i*(bw+gap), (max_h*p)/2, 0])
            bars.add(r)
        bars.move_to([3.8, -0.6, 0])

        # Class labels under bars
        class_labels = VGroup(
            Text("hate", font_size=18),
            Text("offensive", font_size=18),
            Text("neutral", font_size=18),
        ).arrange(RIGHT, buff=gap).move_to(bars.get_bottom() + DOWN*0.35)

        self.play(LaggedStart(*[GrowFromCenter(b) for b in bars], lag_ratio=0.15), run_time=1.2)
        self.play(FadeIn(class_labels, shift=UP*0.1), run_time=1.0)

        # (Optional) subtle highlight on the max bar
        self.play(Indicate(bars[1], scale_factor=1.05), run_time=2.0)

        # Keep things grouped so you can fade them out together later if needed:
        classifier_group  = VGroup(clf, arrow_to_clf)
        predictions_group = VGroup(softmax_lbl, bars, class_labels)

        # Group all on-screen visuals you want to shift together (exclude the big title)
        ui = VGroup(
            pooled,          # box + "Set Embedding" label (your pooled VGroup)
            max_vec,         # the orange bars inside the pooled box
            clf,             # classifier box + its label
            arrow_to_clf,    # arrow from set embedding to classifier
            arrow_to_out,    # arrow from classifier to "logits→softmax"
            output_lbl,      # "Output"
            softmax_lbl,     # "logits → softmax"
            bars,            # probability bars
            class_labels,    # "hate / offensive / neutral"
        )

        self.play(FadeOut(title), ui.animate.shift(UP * 2.8), run_time=1.0)

        # --- MULTI-OBJECTIVE LOSS fan-out (left -> right), 3s pause between each ---

        # Main loss block on the far left
        loss_box  = RoundedRectangle(corner_radius=0.18, width=3.2, height=1.1).set_stroke(WHITE, 2)
        loss_text = Text("Multi-Objective Loss", font_size=26, weight=BOLD).scale(0.9).move_to(loss_box.get_center())
        loss_grp  = VGroup(loss_box, loss_text).move_to([-4.8, -0.4, 0])
        self.play(FadeIn(loss_grp, shift=RIGHT), run_time=0.6)

        # Individual loss "chips" laid out to the right (top→bottom)
        chip_ce  = VGroup(
            RoundedRectangle(corner_radius=0.12, width=3.6, height=0.7).set_stroke(GREEN, 2),
            Text("L_CE  (Cross-Entropy)", font_size=24)
        ).move_to([0.6,  0.7, 0])

        chip_t   = VGroup(
            RoundedRectangle(corner_radius=0.12, width=3.0, height=0.7).set_stroke(YELLOW, 2),
            Text("L_ind_DPO", font_size=24)
        ).move_to([1.2, -0.4, 0])

        chip_s   = VGroup(
            RoundedRectangle(corner_radius=0.12, width=3.0, height=0.7).set_stroke(ORANGE, 2),
            Text("L_set_DPO", font_size=24)
        ).move_to([0.6, -1.5, 0])

        chips = [chip_ce, chip_t, chip_s]

        # Sequentially create arrow -> chip, with 3s pause between each
        for chip in chips:
            # Draw arrow from the loss box to this chip
            arr = Arrow(
                loss_box.get_right() + RIGHT * 0.02,
                chip.get_left()      + LEFT  * 0.02,
                buff=0.00, tip_length=0.12, stroke_width=3
            )
            self.play(Create(arr), FadeIn(chip, shift=RIGHT*0.1), run_time=0.8)
            self.wait(10.0)

        # --- After the last chip/arrow, display the combined loss formula ---
        formula = MathTex(
            r"L_{\text{total}} = \lambda_{CE} \times L_{CE}"
            r" + \lambda_{\text{ind}} \times L_{\text{ind\_DPO}}"
            r" + \lambda_{\text{set}} \times L_{\text{set\_DPO}}"
        ).scale(0.9)
        formula.next_to(chips[-1], DOWN, buff=1.0)  # place beneath the bottom chip

        self.play(Write(formula), run_time=1.5)
        self.wait(3.0)

        # --- Fade entire screen to black ---
        fade_rect = Rectangle(width=config.frame_width, height=config.frame_height)
        fade_rect.set_fill(BLACK, opacity=1).set_stroke(width=0)
        fade_rect.move_to(ORIGIN)

        self.play(FadeIn(fade_rect, run_time=1.5))
        self.wait(0.5)

