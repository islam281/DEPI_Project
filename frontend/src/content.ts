export const suggestedQuestions = ['أين ولد صلاح الدين الأيوبي؟', 'ما موضوع الكتاب؟', 'ما أبرز الشخصيات المذكورة في الكتاب؟']

export const statusLabels: Record<string, string> = {
  answered: 'إجابة من الكتاب', partial_answer: 'إجابة جزئية', insufficient_evidence: 'معلومات غير كافية',
  grounding_failed: 'تعذّر توثيق الإجابة', answer_quality_failed: 'تعذّر اعتماد الإجابة',
  validation_error: 'تعذّر التحقق من الإجابة', quality_error: 'تعذّر التحقق من الجودة',
  conversational: 'محادثة', out_of_scope: 'خارج نطاق الكتاب',
}
