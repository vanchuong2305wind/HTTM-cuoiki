"""Scripted examples for the document QA demo."""

from src.llm.mock_client import MockLLMClient


CONTEXT_SAMPLES = {
    "library": {
        "title": "Lịch thư viện",
        "source": "Thông báo thư viện · Tình huống minh họa",
        "question": "Thứ Sáu trong tuần thi, thư viện đóng cửa lúc mấy giờ?",
        "context": (
            "Trong tuần học bình thường, thư viện đóng cửa lúc 20:00 từ thứ Hai đến thứ Sáu.\n\n"
            "Trong tuần thi, thư viện mở đến 22:00 từ thứ Hai đến thứ Sáu để sinh viên có thêm thời gian ôn tập.\n\n"
            "Thứ Bảy, thư viện đóng cửa lúc 18:00 trong cả hai giai đoạn."
        ),
        "answer": "22:00",
        "first_answer": "20:00",
        "reflection": "Mình đã dùng giờ của tuần học bình thường. Câu hỏi nói về tuần thi, nên cần dùng lịch riêng của tuần thi cho thứ Sáu.",
        "evidence": "Trong tuần thi, thư viện mở đến 22:00 từ thứ Hai đến thứ Sáu để sinh viên có thêm thời gian ôn tập.",
    },
    "world-cup": {
        "title": "World Cup 2022",
        "source": "Tóm tắt báo cáo trận chung kết của FIFA",
        "source_url": "https://www.fifa.com/en/tournaments/mens/worldcup/qatar2022/articles/france-argentina-lionel-messi-kylian-mbappe-fifa-world-cup-qatar-2022",
        "question": "Đội nào vô địch World Cup nam 2022?",
        "context": (
            "Trận chung kết World Cup nam 2022 diễn ra giữa Argentina và Pháp tại sân Lusail.\n\n"
            "Hai đội hòa 3–3 sau hiệp phụ. Argentina thắng Pháp 4–2 trong loạt luân lưu và giành chức vô địch."
        ),
        "answer": "Argentina",
        "first_answer": "Pháp",
        "reflection": "Mình nhầm đội vào chung kết với đội vô địch. Cần đọc câu nêu kết quả luân lưu để xác định đội thắng.",
        "evidence": "Argentina thắng Pháp 4–2 trong loạt luân lưu và giành chức vô địch.",
    },
    "lab": {
        "title": "Đặt phòng lab",
        "source": "Quy định đặt phòng · Tình huống minh họa",
        "question": "Phòng đã được đặt 08:00–09:00. Sinh viên muốn đặt 09:00–10:00 thì có được không?",
        "context": (
            "Phòng lab chỉ phục vụ một nhóm tại một thời điểm. Từ chối yêu cầu nếu hai ca có thời gian sử dụng chung.\n\n"
            "Ca mới được phép bắt đầu đúng lúc ca trước kết thúc. Ca đã đặt hôm nay diễn ra từ 08:00 đến 09:00."
        ),
        "answer": "Có",
        "first_answer": "Không",
        "reflection": "Mình đã coi hai ca chạm nhau tại 09:00 là trùng lịch. Quy định cho phép ca mới bắt đầu đúng lúc ca trước kết thúc.",
        "evidence": "Ca mới được phép bắt đầu đúng lúc ca trước kết thúc.",
    },
}


def build_context_sample_mock(sample: dict) -> MockLLMClient:
    return MockLLMClient(
        responses=[
            f"Finish[{sample['first_answer']}]",
            sample["reflection"],
            f"Finish[{sample['answer']}]",
        ],
        model="offline-mock",
    )
