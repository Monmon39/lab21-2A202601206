# Lab 21 - Evaluation Report

**Họ tên**: Nguyễn Minh Dương  
**MSSV**: 2A202601206  
**Ngày**: 21/08/2026  
**Tier**: `T4`  
**Base model**: `unsloth/Qwen3.5-4B`  
**GPU thực tế**: Tesla T4, CUDA `sm_75`, 14.6 GB VRAM, precision `fp16`

> Các số liệu trong báo cáo được lấy từ lần chạy Colab T4 với `EVAL_LIMIT=8`. Các giá trị được ghi lại trong thư mục `results/`.

---

## 1. Setup

| | |
|---|---|
| Dataset | Corpus mặc định: 250 ticket CSKH tiếng Việt sang JSON triage |
| Train / val | 225 / 25, seed 42 |
| Eval | 8 mẫu target / 8 mẫu regression |
| `max_length` | 1024; p95 đo được là 98, `suggested_max_length` là 256 |
| `MASK_MODE` | `assistant-only` |
| Epochs / max_steps | 2 epochs / 30 optimizer steps |

**Template có giữ khối `<think>` không?** Có. File `results/template_check.json` ghi `ok=true`, `open_tag_present=true`, `body_present=true`. Điều này cho thấy chat template của model không làm mất nội dung suy luận trước khi dữ liệu đi qua bước mask.

Trong lần chạy này, GPU T4 không hỗ trợ bf16 thật nên pipeline dùng `fp16` với gradient scaling. Đây là lựa chọn phù hợp với phần cứng vì T4 thuộc kiến trúc Turing (`sm_75`). Token stats cũng cho thấy corpus khá ngắn: p95 chỉ 98 token và mẫu dài nhất 101 token. Tôi vẫn giữ `max_length=1024` theo tier T4 để đồng bộ với notebook chạy trên Colab.

---

## 2. Mask Proof (NB1)

| | |
|---|---|
| `supervised_fraction` | 0.4149 |
| `n_supervised / n_total` | 39 / 94 |
| Câu trả lời nằm trong loss | true |
| Câu hỏi KHÔNG nằm trong loss | true |

Dán 3-5 dòng đầu của đoạn được tính loss:

```text
</think>

{"intent": "doi_tra", "urgency": "trung_binh", "product": "balo laptop", "sentiment": "trung_tinh"}<|im_end|>
```

Kết quả NB1 chứng minh loss mask hoạt động đúng. Với `assistant-only`, phần được tính loss chứa câu trả lời JSON của assistant, còn câu hỏi và ticket của user không bị đưa vào loss. Khi so sánh với chế độ `everything`, supervised fraction tăng lên 100%, tức là cả prompt cũng bị học theo. Vì vậy `assistant-only` là lựa chọn đúng cho bài này: model học cách sinh câu trả lời, không học cách lặp lại đầu vào.

---

## 3. Ba Baseline (NB2 - đo trước khi train)

| Run | target | regression | format | latency (ms) |
|---|---:|---:|---:|---:|
| (a) base + naive prompt | 0.0000 | 0.7500 | 0.0000 | 3373.8 |
| (b) base + optimized prompt | 0.6875 | 0.7500 | 1.0000 | 1033.5 |
| (c) LoRA fine-tune | 0.9375 | 0.7500 | 1.0000 | 1579.2 |

**(b) có thật sự mạnh hơn (a) không?** Có. Baseline naive prompt có target 0.0000 và format 0.0000, trong khi optimized prompt đạt target 0.6875 và format 1.0000. Điều này cho thấy prompt tốt đã cải thiện mạnh khả năng xuất JSON đúng schema trước cả khi fine-tune. Tôi không sửa `OPTIMIZED_PROMPT`; SHA ghi nhận trong `baselines_frozen.json` là `719e74d3b6232053`.

Fine-tune đạt target 0.9375, cao hơn optimized prompt 0.2500 điểm. Regression giữ nguyên ở 0.7500 và format vẫn là 1.0000. Điều này cho thấy LoRA đã học tốt tác vụ triage mà không làm giảm điểm regression trong lần đánh giá này.

---

## 4. Giải Phẫu Cấu Hình Sai (NB4)

| Run | vị trí | r | trainable | LR | train loss (NB4) | target (NB5 §4) | s | VRAM GB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `correct` | text-linear | 16 | 32,464,896 | 1e-4 | 0.6274 | 0.9375 | 941.2 | 12.01 |
| `attn_only` | q,v | 283 | 32,456,704 | 1e-4 | 0.5384 | 0.9375 | 790.7 | 12.02 |
| `wrong_lr` | text-linear | 16 | 32,464,896 | 1e-5 | 1.5704 | 0.0000 | 923.4 | 12.01 |
| `qlora` | text-linear | 16 | 32,464,896 | 1e-4 | 0.7058 | 0.8438 | 998.6 | 7.09 |

**4.1 - `attn_only` có cùng số tham số huấn luyện với `correct`. Trên tập target nó thắng, thua, hay hoà? Thứ tự đó có giống thứ tự theo train loss không? Điều đó nói gì về rank so với vị trí gắn adapter?**

`attn_only` hoà với `correct` trên target, cả hai đều đạt 0.9375. Tuy nhiên `attn_only` có train loss thấp hơn, 0.5384 so với 0.6274 của `correct`. Điều này cho thấy train loss không đủ để xếp hạng chất lượng adapter. Vì `attn_only` đã được nâng rank lên 283 để khớp ngân sách tham số với `correct`, kết quả này nói rằng trong tác vụ hẹp như triage JSON, rank và ngân sách tham số có thể bù được khá nhiều cho khác biệt về vị trí gắn adapter. Nếu so sánh q,v rank 16 với text-linear rank 16 thì sẽ không công bằng vì số tham số huấn luyện chênh lệch rất lớn.

**4.2 - `wrong_lr` chỉ khác đúng một con số. Đường loss khác nhau ra sao? Nếu chỉ nhìn loss mà không biết LR, bạn sẽ kết luận sai điều gì?**

`wrong_lr` dùng cùng vị trí text-linear và cùng rank 16 như `correct`, nhưng learning rate giảm từ 1e-4 xuống 1e-5. Train loss cuối là 1.5704, cao hơn nhiều so với 0.6274 của `correct`. Target score của `wrong_lr` là 0.0000 và format cũng là 0.0000. Nếu chỉ nhìn thấy loss có thay đổi qua các step, tôi có thể nghĩ model vẫn đang học, nhưng task metric cho thấy cấu hình này không tạo ra hành vi mong muốn. Kết quả này nhấn mạnh learning rate là một đòn bẩy rất quan trọng trong LoRA.

**4.3 - `qlora` tiết kiệm bao nhiêu VRAM, trả giá bằng gì? Số đo của bạn có ủng hộ khuyến nghị "không dùng QLoRA cho dòng model này" không?**

`qlora` giảm peak VRAM từ khoảng 12.01 GB của `correct` xuống 7.09 GB, tiết kiệm khoảng 4.92 GB. Đổi lại, target giảm từ 0.9375 xuống 0.8438 và latency tăng lên 1845.4 ms. Format vẫn đạt 1.0000, nên QLoRA vẫn giữ được cấu trúc JSON, nhưng chất lượng target thấp hơn. Số đo này ủng hộ khuyến nghị nên ưu tiên LoRA 16-bit cho Qwen3.5 nếu VRAM cho phép; QLoRA hữu ích khi cần tiết kiệm bộ nhớ, nhưng có chi phí chất lượng rõ ràng.

---

## 5. Phán Quyết (NB5)

**Kết quả cổng hồi quy**: PASSED  
`target Δ = +0.2500` · `regression Δ = +0.0000` · `valid_trace_rate = 0.0000`

Fine-tune vượt baseline (b) trên target: 0.9375 so với 0.6875. Đây là mức tăng +0.2500, trong khi regression không giảm, vẫn giữ ở 0.7500. Format của fine-tune đạt 1.0000, nghĩa là model vẫn sinh JSON đúng các khóa yêu cầu. Latency của fine-tune là 1579.2 ms, chậm hơn optimized prompt nhưng vẫn trong mức chấp nhận được đối với một tác vụ phân loại ticket. Cổng hồi quy trả về PASSED vì model vừa cải thiện target task, vừa không làm giảm năng lực regression trong lần đo này. Kết quả này cho thấy fine-tune có lợi ích thực tế so với chỉ dùng prompt tốt, ít nhất trên tập đánh giá đã chạy.

---

## 6. Định Tính - Bắt Buộc Có Cả Ca Thua

| # | Ticket rút gọn | Nhãn đúng | (b) prompt | (c) fine-tune | Nhận xét |
|---:|---|---|---|---|---|
| 1 | Chuột không dây, yêu cầu trả lại | `doi_tra`, sản phẩm `chuột không dây` | baseline tổng thể 0.6875 | score 1.00 | FT thắng, JSON đúng schema và nhận diện đúng intent. |
| 2 | Đèn bàn LED bị vỡ khi nhận, gấp | `san_pham_loi`, urgency `cao` | baseline tổng thể 0.6875 | score 1.00 | FT thắng, tín hiệu lỗi sản phẩm và mức gấp rất rõ. |
| 3 | Bình giữ nhiệt, chưa thấy tiền | `hoan_tien`, sản phẩm `bình giữ nhiệt` | baseline tổng thể 0.6875 | score 0.75 | FT mất điểm ở một trường, cần kiểm tra lại sentiment hoặc urgency. |
| 4 | Nồi chiên không dầu, thiếu phụ kiện | `san_pham_loi`, sản phẩm `nồi chiên không dầu` | baseline tổng thể 0.6875 | score 0.75 | FT chưa đạt tối đa, nhưng vẫn đúng phần lớn cấu trúc triage. |
| 5 | Balo laptop, đổi size, hỏi cho biết | `doi_tra`, urgency `thap` | baseline tổng thể 0.6875 | score 1.00 | FT thắng, product và intent rõ ràng. |

Các ca fine-tune chưa đạt tối đa thường là những ticket có nhiều tín hiệu cùng lúc, ví dụ vừa có yêu cầu hoàn tiền vừa có sắc thái cảm xúc không thật rõ. Với các ticket có intent và urgency rõ, fine-tune sinh JSON ổn định hơn. Nhìn chung model học tốt schema triage, nhưng vẫn có thể mất điểm ở một trường nhỏ khi câu ticket ngắn hoặc tín hiệu nhãn chưa thật tách bạch.

---

## 7. Kết Luận & Điều Tôi Học Được

**Kết luận.** Tôi có thể xem bản fine-tune này là một ứng viên tốt cho bài toán triage JSON vì nó vượt optimized prompt trên target task: 0.9375 so với 0.6875, tăng +0.2500. Điểm regression giữ nguyên ở 0.7500, nên trong lần đo này chưa thấy dấu hiệu model đánh đổi năng lực chung để lấy điểm target. Format cũng đạt 1.0000, rất quan trọng vì đầu ra của bài toán là JSON có schema cố định. Tuy vậy, quyết định deploy thực tế vẫn nên đi kèm thêm một vòng đánh giá rộng hơn và kiểm tra lỗi định tính, nhất là với các ticket có tín hiệu nhập nhằng. Đòn bẩy quan trọng nhất tôi quan sát được là mask đúng, prompt baseline mạnh và learning rate. Mask đảm bảo model học câu trả lời thay vì học lại prompt. Prompt mạnh tạo ra một mốc so sánh công bằng. Learning rate quyết định rõ ràng việc LoRA có học được hành vi mới hay không, thể hiện qua run `wrong_lr` có target bằng 0.0000.

**Ba điều tôi học được**:
1. Không được tin loss mask bằng cảm giác; phải decode ngược phần supervised để kiểm tra câu trả lời có nằm trong loss và câu hỏi có bị che không.
2. Fine-tune chỉ có ý nghĩa khi vượt được baseline prompt mạnh. Nếu chỉ thắng một prompt yếu thì kết luận không thuyết phục.
3. Train loss không phải là câu trả lời cuối cùng. Cần đánh giá bằng target, regression, format và latency thì mới thấy cấu hình nào thật sự tốt.

**Nếu có thêm 2 giờ nữa, tôi sẽ thử:** chạy thêm một lượt đánh giá rộng hơn, lưu đầy đủ prediction của baseline (b) và fine-tune cho từng mẫu để phân tích định tính chi tiết hơn.

---

## Phụ Lục - Thưởng Đã Làm

- [ ] B1 NB6 merge + hot-swap
- [ ] B2 dataset miền riêng (`data/CUSTOM_DATASET.md`)
- [ ] B3 reasoning-trace collapse, hai `MASK_MODE`, kèm `valid_trace_rate`
- [ ] B4 quét rank có kiểm soát
- [ ] B5 HuggingFace Hub
